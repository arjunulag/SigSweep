# sigsweep

De novo mutational signature extraction across four mutation types at once
(SBS96 + ID83 + CNV84 + SV32, 295 channels). It uses bootstrapped NMF, split
into small cached jobs so a full rank sweep runs in parallel and re-runs in
seconds.

**Example report (synthetic data):** https://sigsweep.vercel.app

![Example report](docs/report.png)

## Why I built this

For my HRD paper I concatenated four PCAWG mutation matrices into one
295-channel catalog. I ran NMF on it with SigProfilerExtractor and found a
signature (CH295E) that separates HRD+ from HRD− tumours. The extraction was
the painful part. It ran on my laptop for hours to days. If it crashed halfway,
I started over. If I wanted to try a different stability cutoff or rank range,
I started over again.

Most of that work is independent. Every (rank, bootstrap replicate) pair is its
own NMF fit, and nothing about one fit depends on another. So I rewrote the
extraction from scratch in NumPy. I split it into one task per fit and ran it
with [Flyte](https://flyte.org), which runs the fits in parallel, retries
failures and caches every result. A fit that has already run never runs again
unless its inputs or its code change.

In practice that changes how you do the analysis. On the real PCAWG catalog,
the first sweep (144 fits) took 18 minutes. After that, looking at a different
rank took 3–9 seconds.

## How it works

1. **Bootstrap + NMF** (`sigsweep/nmf.py`). Resample every count from a
   Poisson, then fit `V ≈ W·H` with KL-divergence multiplicative updates (the
   maximum-likelihood objective for count data). One task per fit.
2. **Consensus** (`sigsweep/consensus.py`). Each replicate returns its k
   signatures in a random order. I match them one-to-one to k centroids with
   the Hungarian algorithm on cosine distance, update the centroids, and repeat
   until it settles. A signature's stability is the silhouette of its cluster:
   1.0 means every bootstrap found it.
3. **Pick a rank** (`sigsweep/evaluate.py`). The default is the largest rank
   where mean stability ≥ 0.80 and every signature ≥ 0.20, which is roughly
   the SigProfiler rule. If that ends up being the top of the range I searched,
   the report says so.
4. **Evaluate**. Refit activities with NNLS, then score each signature's share
   of a tumour's activity as an HRD predictor (AUROC, AUPRC, Mann-Whitney).
   Also run a 5-fold cross-validated logistic regression on all the shares.
   When comparing against known signatures, I normalise each modality block
   first. Otherwise SBS, which is usually over 80% of the counts, decides the
   whole cosine.
5. **Report**. One HTML file with the rank curves, every signature's profile
   split by modality, ROC curves and per-cancer-type activity. It renders in
   the Flyte UI and is also saved to `outputs/`.

`pipeline.py` wires those steps together as tasks. `run.py` is the command
line.

## Results

### Synthetic data

Real PCAWG data is access-controlled, so `sigsweep/simulate.py` makes a fake
cohort in the same 295-channel layout. It has six planted signatures that I
built by hand to look roughly like clock-like, HRD, tobacco, APOBEC, MMR
deficiency and chromothripsis (not copied from COSMIC). It also has an HRD
label with some noise added on purpose. Running the default (`python run.py`,
600 tumours, ranks 3–8, 8 bootstraps each):

- Stability stays high through k = 6 and falls apart at k = 7, so it picks
  **k = 6**, which is right.
- All six planted signatures come back with cosine **0.960–0.999** (HRD:
  0.999).
- The recovered HRD signature alone gets **AUROC 0.997**.
- 78 s the first time and about 1 s after that, all from cache.

One thing I didn't expect: the PCAWG matrix rescales SBS to 10,000
pseudo-counts per tumour but leaves the other three modalities raw. I added
the same rescaling to the simulator (`--sbs-pseudocounts 10000`) and tested it
with 800 tumours and 8 bootstraps over ranks 4–8. With rescaling, a **7th
stable signature** shows up that isn't really there (mean stability 0.994,
minimum 0.978). Without rescaling, 6 is the largest stable rank. Rescaling one
block per tumour breaks the low-rank structure, and NMF uses an extra
component to soak it up. That's something to keep in mind when choosing a rank
for a multimodal catalog.

### Real PCAWG data

Ranks 2–10 with 16 bootstraps each, on my 295-channel matrix (2,418 tumours).
I evaluated it on the same 1,491 tumours with HRD calls that I used in the
paper (96 HRD+) and compared it with my published 5-signature model
(CH295A–E):

| k | Best single-signature HRD AUROC | Cross-validated LR AUROC | Closest match to CH295E (cosine) |
|---|---|---|---|
| 4 | 0.771 | 0.722 | 0.748 |
| 5 | 0.760 | 0.713 | 0.659 |
| 6 | 0.917 | 0.930 | 0.707 |
| 7 | 0.910 | 0.935 | 0.736 |
| 10 | 0.905 | 0.968 | 0.756 |

The published CH295E gets AUROC 0.955 on its own, and 0.957 with logistic
regression.

So this doesn't reproduce the paper yet. An HRD signature does come out, but
only at k ≥ 6, and it's a bit weaker than CH295E. At k = 5 it doesn't come out
at all, so my 5-signature solution and this one disagree. SigProfilerExtractor
does a few things I haven't added: it normalises hypermutated samples, runs a
lot more replicates and has a refinement step. Those are what I'd try next.
Since the fits are cached, each of those experiments only reruns what it
actually changes.

The rank-selection rule also picked k = 10 on this data, which was the top of
the range. On real tumours stability never drops off the way it does on the
synthetic set, because there are a lot more real processes. That's why the
report now warns when the chosen rank sits on the edge.

## Running it

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run.py                   # synthetic demo, ~1-2 min
python run.py                   # same thing again, ~1 s (cached)
python run.py --max-rank 10     # only ranks 9 and 10 are new work
python run.py --force-rank 5    # look at a specific rank, no refitting
pytest                          # 30 tests, including full pipeline runs
```

Each run saves `report.html`, `signatures.tsv` and `activities.tsv` to
`outputs/<run>/`. `python scripts/build_site.py` rebuilds the example page in
`site/` from the synthetic run.

**On your own data:**

```bash
python run.py --source tsv --matrix combined.tsv --labels labels.tsv --reference published.tsv
```

- `--matrix`: channels × samples, first column is the channel name
- `--labels`: columns `sample`, `label` (true/false) and optionally `group`
- `--reference`: optional, channels × signatures to compare against

For PCAWG, `python -m sigsweep.pcawg pcawg_metadata.tsv PCAWG_HRD_STATUS.txt
labels.tsv` makes the labels file. It joins `Histology::specimen` keys to
aliquot IDs the same way my HRD scripts do.

**On a cluster:** `python run.py --remote` submits the same pipeline to
whatever Flyte cluster your `flyte create config` points at. There, every
NMF fit gets its own container, so something SigProfiler-sized
(`--replicates 100 --max-rank 25`) spreads out instead of queueing.
`--batch-size` puts several fits in one task if container start-up starts to
dominate. I've only run this locally so far, so treat the remote path as
untested.

## Two things that tripped me up

**Caching didn't notice when I changed library code.** Flyte's default cache
key hashes the task function itself, not the functions it imports. So when I
changed `nmf.py`, it kept handing back old fits. I fixed it with `cache_on()`
in `pipeline.py`, which adds a hash of the specific modules each task uses to
its cache key. Now changing `report.py` only re-renders the report, and
changing `nmf.py` reruns the fits.

**More threads made NMF slower.** At k ≤ 10 the matrix multiplies are tall
and skinny, and multithreaded OpenBLAS was 6× slower than a single thread
(10 ms vs 1.7 ms per `W @ H` on a 295 × 800 matrix). Each task pins BLAS to
one thread, and the parallelism comes from running many fits at once.

## Layout

```
pipeline.py          tasks + the discover() workflow
run.py               command line
sigsweep/
  channels.py        the SBS96 + ID83 + CNV84 + SV32 channel layout
  simulate.py        synthetic cohort with planted signatures
  nmf.py             Poisson bootstrap, KL-NMF, NNLS refit
  consensus.py       aligning replicates + stability
  evaluate.py        rank selection, AUROC / logistic regression, matching
  catalog.py         loading and saving catalogs
  pcawg.py           PCAWG label join
  report.py          the HTML report
tests/
```

## Data

None of the PCAWG matrices, metadata or HRD calls are in this repo. They're
per-sample data with their own access terms. `.tsv`, `.csv`, `.txt`, `.npz`
and `outputs/` are all git-ignored so they can't get committed by accident.
The synthetic cohort is there so the whole thing runs without them.

Related: [HRDCode](https://github.com/arjunulag/HRDCode), the original
analysis scripts for the HRD paper.

MIT licensed.
