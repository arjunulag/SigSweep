"""SigSweep: multimodal mutational-signature discovery as a Flyte 2 pipeline.

    prepare_catalog ──► fit_replicates (k, seeds) × (ranks × batches)   ← fan-out, cached, retried
                        │
                        ├─► consensus_for_rank (k)                       ← one per rank, cached
                        │
                        └─► select rank ─► evaluate_solution ─► build_report (Flyte report tab)

Run locally:   python run.py                      (or: flyte run --local pipeline.py discover)
Run on a cluster: python run.py --remote            (after `flyte create config ...`)
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import flyte
import flyte.report
import numpy as np
from flyte.io import File

from sigsweep.catalog import (UNLABELLED, Catalog, group_from_sample, read_labels,
                              read_matrix, read_signatures)
from sigsweep.channels import modality_blocks
from sigsweep.consensus import consensus
from sigsweep.evaluate import (RankPolicy, evaluate_labels, match_signatures,
                               reconstruction_metrics, select_rank)
from sigsweep.nmf import kl_nmf, nnls_refit, poisson_bootstrap
from sigsweep.report import ReportData, render_document, render_html
from sigsweep.simulate import simulate_cohort

# --------------------------------------------------------------------------- environments

# One BLAS thread per process: with k <= ~10 the NMF products have a tiny inner
# dimension and a threaded BLAS is several times slower. Parallelism comes from
# Flyte running many replicate tasks at once instead.
SINGLE_THREAD = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

image = flyte.Image.from_debian_base(name="sigsweep", python_version=(3, 12)).with_pip_packages(
    "numpy>=1.26", "scipy>=1.11", "scikit-learn>=1.4", "pandas>=2.1")

# Many small, CPU-bound, deterministic tasks.
nmf_env = flyte.TaskEnvironment(
    name="sigsweep-nmf", image=image, env_vars=SINGLE_THREAD,
    resources=flyte.Resources(cpu=1, memory="1Gi"))

# Consensus, refit, evaluation and the report: a few larger tasks.
analysis_env = flyte.TaskEnvironment(
    name="sigsweep-analysis", image=image, env_vars=SINGLE_THREAD,
    resources=flyte.Resources(cpu=2, memory="4Gi"))

# The orchestrating task is never cached: it is cheap, and re-running it is how
# a changed policy (say, a new stability threshold) picks up cached children.
driver_env = flyte.TaskEnvironment(
    name="sigsweep", image=image, env_vars=SINGLE_THREAD,
    resources=flyte.Resources(cpu=1, memory="2Gi"), depends_on=[nmf_env, analysis_env])



def cache_on(*modules: str) -> flyte.Cache:
    """Cache keyed on the task's inputs, its own source, *and* the library
    modules it calls.

    Flyte's "auto" policy hashes the task function body only, so an edit to
    sigsweep/nmf.py would otherwise keep serving stale fits. Salting with the
    modules a task depends on keeps invalidation precise: editing report.py
    re-renders the report without refitting a single NMF replicate.
    """
    h = hashlib.sha256()
    for m in sorted(modules):
        source = (Path(__file__).parent / "sigsweep" / f"{m}.py").read_bytes()
        h.update(source.replace(b"\r\n", b"\n"))   # same salt on Windows and Linux checkouts
    return flyte.Cache(behavior="auto", salt=h.hexdigest()[:16])


# --------------------------------------------------------------------------- types

@dataclass
class CatalogInfo:
    bundle: File
    digest: str
    source: str
    n_channels: int
    n_samples: int
    n_labelled: int
    n_pos: int
    modalities: list[str]
    has_truth: bool
    has_reference: bool


@dataclass
class NMFParams:
    max_iter: int = 5000
    tol: float = 1e-5


@dataclass
class Replicate:
    k: int
    seed: int
    signatures: list[list[float]]   # channels x k
    kl: float
    n_iter: int
    converged: bool


@dataclass
class RankSolution:
    k: int
    signatures: list[list[float]]   # channels x k consensus
    stability: list[float]
    mean_stability: float
    min_stability: float
    rel_error: float
    mean_cosine: float
    n_replicates: int
    converged_fraction: float


@dataclass
class Match:
    found: str
    reference: str
    cosine: float
    per_modality: dict[str, float]


@dataclass
class SignatureScore:
    signature: str
    auroc: float
    auprc: float
    mann_whitney_p: float
    median_pos: float
    median_neg: float


@dataclass
class Evaluation:
    k: int
    signature_names: list[str]
    signatures_tsv: File
    activities_tsv: File
    scores: list[SignatureScore] = field(default_factory=list)
    best_signature: Optional[str] = None
    best_roc: list[list[float]] = field(default_factory=list)
    lr_auroc: Optional[float] = None
    lr_roc: list[list[float]] = field(default_factory=list)
    truth_matches: list[Match] = field(default_factory=list)
    reference_matches: list[Match] = field(default_factory=list)
    group_names: list[str] = field(default_factory=list)
    group_sizes: list[int] = field(default_factory=list)
    group_means: list[list[float]] = field(default_factory=list)


@dataclass
class DiscoveryResult:
    chosen_rank: int
    reason: str
    report: File
    signatures_tsv: File
    activities_tsv: File
    best_signature: Optional[str]
    best_auroc: Optional[float]
    lr_auroc: Optional[float]
    ranks: list[int]
    mean_stability: list[float]
    min_stability: list[float]
    rel_error: list[float]


def _load(info: CatalogInfo) -> Catalog:
    return Catalog.load(info.bundle.download_sync())


def _signature_names(k: int) -> list[str]:
    return [f"SF{k}{chr(ord('A') + i)}" for i in range(k)]   # SF6A, SF6B, ...


def replicate_seed(base: int, k: int, r: int) -> int:
    return base * 1_000_003 + k * 10_007 + r


# --------------------------------------------------------------------------- tasks

@analysis_env.task(cache=cache_on("catalog", "channels", "simulate"))
async def prepare_catalog(
    source: str = "synthetic",
    n_samples: int = 600,
    seed: int = 7,
    sbs_pseudocounts: int = 0,
    matrix: Optional[File] = None,
    labels: Optional[File] = None,
    reference: Optional[File] = None,
) -> CatalogInfo:
    """Build the catalog bundle, from the simulator or from user TSVs."""
    if source == "synthetic":
        c = simulate_cohort(n_samples=n_samples, seed=seed,
                            sbs_pseudocounts=sbs_pseudocounts or None)
        cat = Catalog(V=c.V, channels=c.channels, samples=c.samples, labels=c.labels,
                      groups=c.groups, truth=c.truth, truth_names=c.truth_names)
    elif source == "tsv":
        if matrix is None:
            raise ValueError("source='tsv' needs a matrix file")
        V, channels, samples = read_matrix(await matrix.download())
        if labels is not None:
            lab, groups = read_labels(await labels.download(), samples)
        else:
            lab, groups = np.full(len(samples), UNLABELLED), [""] * len(samples)
        groups = [g or group_from_sample(s) for g, s in zip(groups, samples)]
        cat = Catalog(V=V, channels=channels, samples=samples, labels=lab, groups=groups)
    else:
        raise ValueError(f"unknown source {source!r}: use 'synthetic' or 'tsv'")

    if reference is not None:
        cat.reference, cat.reference_names = read_signatures(await reference.download(), cat.channels)

    path = Path(tempfile.mkdtemp()) / "catalog.npz"
    cat.save(path)
    lab = cat.labels[cat.labelled]
    return CatalogInfo(
        bundle=await File.from_local(path), digest=cat.digest(), source=source,
        n_channels=len(cat.channels), n_samples=len(cat.samples),
        n_labelled=int(cat.labelled.sum()), n_pos=int((lab == 1).sum()),
        modalities=list(modality_blocks(cat.channels)),
        has_truth=cat.truth is not None, has_reference=cat.reference is not None)


@nmf_env.task(cache=cache_on("catalog", "nmf"), retries=2)
def fit_replicates(catalog: CatalogInfo, k: int, seeds: list[int], params: NMFParams) -> list[Replicate]:
    """Fit NMF at rank k to one Poisson-resampled catalog per seed.

    Deterministic in (catalog, k, seeds, params), so Flyte's cache makes a
    re-run, or a run that widens the rank range, skip every fit it has seen.
    """
    V = _load(catalog).V
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        fit = kl_nmf(poisson_bootstrap(V, rng), k, seed=s, max_iter=params.max_iter, tol=params.tol)
        out.append(Replicate(k=k, seed=s, signatures=fit.W.tolist(), kl=fit.kl,
                             n_iter=fit.n_iter, converged=fit.converged))
    return out


@analysis_env.task(cache=cache_on("catalog", "consensus", "evaluate", "nmf"))
def consensus_for_rank(catalog: CatalogInfo, k: int, replicates: list[Replicate]) -> RankSolution:
    """Cluster the replicate signatures into k consensus signatures and score the rank."""
    V = _load(catalog).V
    cons = consensus([np.asarray(r.signatures) for r in replicates], [r.kl for r in replicates])
    H = nnls_refit(V, cons.signatures)
    m = reconstruction_metrics(V, cons.signatures, H)
    return RankSolution(
        k=k, signatures=cons.signatures.tolist(), stability=cons.stability.tolist(),
        mean_stability=cons.mean_stability, min_stability=cons.min_stability,
        rel_error=m["rel_error"], mean_cosine=m["mean_cosine"], n_replicates=len(replicates),
        converged_fraction=float(np.mean([r.converged for r in replicates])))


@analysis_env.task(cache=cache_on("catalog", "channels", "consensus", "evaluate", "nmf"))
async def evaluate_solution(catalog: CatalogInfo, solution: RankSolution) -> Evaluation:
    """Refit activities, then score signatures against labels, truth and references."""
    cat = _load(catalog)
    W = np.asarray(solution.signatures)
    names = _signature_names(solution.k)
    H = nnls_refit(cat.V, W)
    props = (H / np.maximum(H.sum(axis=0, keepdims=True), 1e-12)).T    # samples x k
    blocks = modality_blocks(cat.channels)

    out_dir = Path(tempfile.mkdtemp())
    sig_path, act_path = out_dir / "signatures.tsv", out_dir / "activities.tsv"
    with open(sig_path, "w", encoding="utf-8") as f:
        f.write("MutationType\t" + "\t".join(names) + "\n")
        for ch, row in zip(cat.channels, W):
            f.write(ch + "\t" + "\t".join(f"{v:.8g}" for v in row) + "\n")
    with open(act_path, "w", encoding="utf-8") as f:
        f.write("sample\tgroup\tlabel\t" + "\t".join(names) + "\t"
                + "\t".join(n + "_share" for n in names) + "\n")
        for j, s in enumerate(cat.samples):
            lab = "" if cat.labels[j] == UNLABELLED else str(cat.labels[j])
            f.write(f"{s}\t{cat.groups[j]}\t{lab}\t" + "\t".join(f"{v:.6g}" for v in H[:, j]) + "\t"
                    + "\t".join(f"{v:.6f}" for v in props[j]) + "\n")

    ev = Evaluation(k=solution.k, signature_names=names,
                    signatures_tsv=await File.from_local(sig_path),
                    activities_tsv=await File.from_local(act_path))

    mask = cat.labelled
    y = cat.labels[mask]
    if mask.sum() >= 10 and 0 < y.sum() < len(y):
        res = evaluate_labels(props[mask], y, names)
        ev.scores = [SignatureScore(**r) for r in res["per_signature"]]
        ev.best_signature = res["best_signature"]
        ev.best_roc = [list(p) for p in res["best_roc"]]
        if res["logistic_regression"]:
            ev.lr_auroc = res["logistic_regression"]["auroc"]
            ev.lr_roc = [list(p) for p in res["logistic_regression"]["roc"]]
    if cat.truth is not None:
        ev.truth_matches = [Match(**m) for m in
                            match_signatures(W, cat.truth, names, cat.truth_names, blocks)]
    if cat.reference is not None:
        ev.reference_matches = [Match(**m) for m in
                                match_signatures(W, cat.reference, names, cat.reference_names, blocks)]

    groups = sorted({g for g in cat.groups if g})
    if 1 < len(groups) <= 40:
        g_arr = np.array(cat.groups)
        ev.group_names = groups
        ev.group_sizes = [int((g_arr == g).sum()) for g in groups]
        ev.group_means = [props[g_arr == g].mean(axis=0).tolist() for g in groups]
    return ev


@analysis_env.task(cache=cache_on("catalog", "channels", "report"), report=True)
async def build_report(catalog: CatalogInfo, solutions: list[RankSolution], chosen_rank: int,
                       reason: str, evaluation: Evaluation, params: dict[str, str]) -> File:
    """Render the HTML report into this task's Flyte report tab and as a file."""
    cat = _load(catalog)
    sol = next(s for s in solutions if s.k == chosen_rank)
    note = (f"Synthetic cohort with {len(cat.truth_names)} planted signatures"
            if catalog.has_truth else f"Catalog from TSV, digest {catalog.digest}")
    data = ReportData(
        title="SigSweep: multimodal signature discovery",
        source_note=f"{note}. Modalities: {', '.join(catalog.modalities)}.",
        n_channels=catalog.n_channels, n_samples=catalog.n_samples,
        n_labelled=catalog.n_labelled, n_pos=catalog.n_pos,
        ranks=[s.k for s in solutions], mean_stability=[s.mean_stability for s in solutions],
        min_stability=[s.min_stability for s in solutions], rel_error=[s.rel_error for s in solutions],
        mean_cosine=[s.mean_cosine for s in solutions], chosen_rank=chosen_rank, reason=reason,
        n_fits=sum(s.n_replicates for s in solutions), signature_names=evaluation.signature_names,
        signatures=sol.signatures, channels=cat.channels, stability=sol.stability,
        label_rows=[asdict(s) for s in evaluation.scores], best_signature=evaluation.best_signature,
        best_roc=[tuple(p) for p in evaluation.best_roc], lr_auroc=evaluation.lr_auroc,
        lr_roc=[tuple(p) for p in evaluation.lr_roc],
        truth_matches=[asdict(m) for m in evaluation.truth_matches],
        reference_matches=[asdict(m) for m in evaluation.reference_matches],
        group_names=evaluation.group_names, group_sizes=evaluation.group_sizes,
        group_means=evaluation.group_means, params=dict(params))

    await flyte.report.replace.aio(render_html(data))
    await flyte.report.flush.aio()
    path = Path(tempfile.mkdtemp()) / "report.html"
    path.write_text(render_document(data), encoding="utf-8")
    return await File.from_local(path)


# --------------------------------------------------------------------------- driver

@driver_env.task
async def discover(
    source: str = "synthetic",
    n_samples: int = 600,
    data_seed: int = 7,
    sbs_pseudocounts: int = 0,
    matrix: Optional[File] = None,
    labels: Optional[File] = None,
    reference: Optional[File] = None,
    min_rank: int = 3,
    max_rank: int = 8,
    replicates: int = 8,
    batch_size: int = 1,
    seed: int = 0,
    max_iter: int = 5000,
    tol: float = 1e-5,
    min_mean_stability: float = 0.80,
    min_signature_stability: float = 0.20,
    force_rank: int = 0,
) -> DiscoveryResult:
    """De novo signature discovery: fan out NMF over ranks x bootstrap replicates,
    build a consensus per rank, pick the largest stable rank, evaluate, report."""
    if not 2 <= min_rank <= max_rank:
        raise ValueError("need 2 <= min_rank <= max_rank")
    if replicates < 2:
        raise ValueError("need at least 2 replicates per rank to measure stability")

    info = await prepare_catalog(source=source, n_samples=n_samples, seed=data_seed,
                                 sbs_pseudocounts=sbs_pseudocounts, matrix=matrix,
                                 labels=labels, reference=reference)
    params = NMFParams(max_iter=max_iter, tol=tol)
    ranks = list(range(min_rank, max_rank + 1))

    async def explore_rank(k: int) -> RankSolution:
        seeds = [replicate_seed(seed, k, r) for r in range(replicates)]
        batches = [seeds[i:i + batch_size] for i in range(0, len(seeds), batch_size)]
        with flyte.group(f"rank-{k}"):
            fits = await asyncio.gather(*(fit_replicates.aio(info, k, b, params) for b in batches))
            return await consensus_for_rank.aio(info, k, [r for batch in fits for r in batch])

    solutions = list(await asyncio.gather(*(explore_rank(k) for k in ranks)))

    if force_rank:
        if force_rank not in ranks:
            raise ValueError(f"force_rank={force_rank} is outside {min_rank}..{max_rank}")
        chosen, reason = force_rank, "rank fixed by the user (force_rank)"
    else:
        chosen, reason = select_rank(
            ranks, [s.mean_stability for s in solutions], [s.min_stability for s in solutions],
            RankPolicy(min_mean_stability, min_signature_stability))
    solution = next(s for s in solutions if s.k == chosen)

    evaluation = await evaluate_solution(info, solution)
    run_params = {
        "source": source, "catalog digest": info.digest, "ranks": f"{min_rank}..{max_rank}",
        "replicates per rank": str(replicates), "replicates per task": str(batch_size),
        "NMF": f"KL multiplicative updates, tol={tol}, max_iter={max_iter}",
        "bootstrap": "Poisson resampling of every count", "base seed": str(seed),
        "min_mean_stability": str(min_mean_stability),
        "min_signature_stability": str(min_signature_stability),
    }
    if source == "synthetic":
        run_params.update({"synthetic tumours": str(n_samples), "synthetic seed": str(data_seed),
                           "SBS pseudo-counts": str(sbs_pseudocounts or "off (raw counts)")})
    report = await build_report(info, solutions, chosen, reason, evaluation, run_params)

    best = max(evaluation.scores, key=lambda s: s.auroc) if evaluation.scores else None
    return DiscoveryResult(
        chosen_rank=chosen, reason=reason, report=report,
        signatures_tsv=evaluation.signatures_tsv, activities_tsv=evaluation.activities_tsv,
        best_signature=best.signature if best else None, best_auroc=best.auroc if best else None,
        lr_auroc=evaluation.lr_auroc, ranks=ranks,
        mean_stability=[s.mean_stability for s in solutions],
        min_stability=[s.min_stability for s in solutions],
        rel_error=[s.rel_error for s in solutions])


if __name__ == "__main__":
    os.environ.update(SINGLE_THREAD)
    flyte.init()
    run = flyte.run(discover)
    print(run.outputs())
