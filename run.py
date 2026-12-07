"""Run SigSweep and collect its outputs.

    python run.py                                   # synthetic demo, local
    python run.py --max-rank 10 --replicates 16     # bigger sweep; earlier fits come from cache
    python run.py --source tsv --matrix combined.tsv --labels labels.tsv --reference ref.tsv
    python run.py --remote                          # same pipeline on a Flyte cluster

Outputs land in ``outputs/<run name>/``: report.html, signatures.tsv, activities.tsv.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Must be set before NumPy loads its BLAS (see sigsweep/nmf.py).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import flyte  # noqa: E402
from flyte.io import File  # noqa: E402

import pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--remote", action="store_true", help="run on the cluster in your Flyte config")
    ap.add_argument("--config", help="Flyte config file for --remote (default: discovered)")
    ap.add_argument("--source", choices=["synthetic", "tsv"], default="synthetic")
    ap.add_argument("--n-samples", type=int, default=600, help="synthetic tumours")
    ap.add_argument("--data-seed", type=int, default=7, help="synthetic cohort seed")
    ap.add_argument("--sbs-pseudocounts", type=int, default=0,
                    help="rescale the synthetic SBS block to this many counts per tumour (0 = off)")
    ap.add_argument("--matrix", help="channels x samples TSV (source=tsv)")
    ap.add_argument("--labels", help="sample/label[/group] TSV")
    ap.add_argument("--reference", help="channels x signatures TSV to compare against")
    ap.add_argument("--min-rank", type=int, default=3)
    ap.add_argument("--max-rank", type=int, default=8)
    ap.add_argument("--replicates", type=int, default=8, help="bootstrap NMF fits per rank")
    ap.add_argument("--batch-size", type=int, default=1, help="replicates per task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--max-iter", type=int, default=5000)
    ap.add_argument("--min-mean-stability", type=float, default=0.80)
    ap.add_argument("--min-signature-stability", type=float, default=0.20)
    ap.add_argument("--force-rank", type=int, default=0)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    if a.remote:
        flyte.init_from_config(a.config) if a.config else flyte.init_from_config()
    else:
        flyte.init()

    def as_file(p: str | None) -> File | None:
        if not p:
            return None
        if not Path(p).exists():
            raise SystemExit(f"no such file: {p}")
        return File.from_local_sync(p)

    t0 = time.time()
    run = flyte.run(
        pipeline.discover,
        source=a.source, n_samples=a.n_samples, data_seed=a.data_seed,
        sbs_pseudocounts=a.sbs_pseudocounts, matrix=as_file(a.matrix), labels=as_file(a.labels),
        reference=as_file(a.reference), min_rank=a.min_rank, max_rank=a.max_rank,
        replicates=a.replicates, batch_size=a.batch_size, seed=a.seed, max_iter=a.max_iter, tol=a.tol,
        min_mean_stability=a.min_mean_stability, min_signature_stability=a.min_signature_stability,
        force_rank=a.force_rank)
    if a.remote:
        print(f"Run submitted: {run.url}")
        run.wait()
    outputs = run.outputs()
    res = outputs[0] if isinstance(outputs, tuple) else getattr(outputs, "o0", outputs)
    elapsed = time.time() - t0

    run_name = run.name if a.remote else time.strftime("local-%Y%m%d-%H%M%S")
    out = Path(a.out) / run_name
    out.mkdir(parents=True, exist_ok=True)
    for f, name in ((res.report, "report.html"), (res.signatures_tsv, "signatures.tsv"),
                    (res.activities_tsv, "activities.tsv")):
        f.download_sync(str(out / name))

    print(f"\nFinished in {elapsed:.0f} s. Ranks {res.ranks[0]}..{res.ranks[-1]}:")
    print("   k   mean stab   min stab   rel error")
    for k, m, lo, e in zip(res.ranks, res.mean_stability, res.min_stability, res.rel_error):
        print(f"  {k:2d}{'*' if k == res.chosen_rank else ' '}   {m:8.3f}   {lo:8.3f}   {e:9.4f}")
    print(f"Selected k = {res.chosen_rank}: {res.reason}")
    if res.best_auroc is not None:
        print(f"Best single-signature AUROC: {res.best_signature} {res.best_auroc:.3f}"
              + (f"   cross-validated LR AUROC: {res.lr_auroc:.3f}" if res.lr_auroc is not None else ""))
    print(f"Report: {(out / 'report.html').resolve()}")


if __name__ == "__main__":
    main()
