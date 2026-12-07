"""End-to-end: run the Flyte pipeline locally on a small synthetic cohort."""

import time
from pathlib import Path

import flyte
import pytest

import pipeline

SMALL = dict(n_samples=160, min_rank=3, max_rank=5, replicates=3, max_iter=400, seed=11)


@pytest.fixture(scope="module")
def first_run():
    flyte.init()
    t0 = time.time()
    res = flyte.run(pipeline.discover, **SMALL).outputs()
    res = getattr(res, "o0", res)
    return res, time.time() - t0


def test_pipeline_produces_a_complete_result(first_run, tmp_path):
    res, _ = first_run
    assert res.ranks == [3, 4, 5]
    assert res.chosen_rank in res.ranks
    assert len(res.mean_stability) == len(res.rel_error) == 3
    assert res.best_signature is not None and 0.5 < res.best_auroc <= 1.0

    report = Path(res.report.download_sync(str(tmp_path / "report.html"))).read_text(encoding="utf-8")
    assert "SigSweep" in report and "<svg" in report

    sigs = Path(res.signatures_tsv.download_sync(str(tmp_path / "s.tsv"))).read_text().splitlines()
    assert len(sigs) == 1 + 295 and sigs[0].count("\t") == res.chosen_rank

    acts = Path(res.activities_tsv.download_sync(str(tmp_path / "a.tsv"))).read_text().splitlines()
    assert len(acts) == 1 + SMALL["n_samples"]


def test_rerun_is_served_from_cache(first_run):
    res, first = first_run
    t0 = time.time()
    again = flyte.run(pipeline.discover, **SMALL).outputs()
    again = getattr(again, "o0", again)
    assert again.mean_stability == res.mean_stability
    assert time.time() - t0 < max(5.0, first / 3)


def test_changing_only_the_policy_reuses_every_fit(first_run):
    # A stricter threshold changes the selection but needs no new NMF fits.
    t0 = time.time()
    strict = flyte.run(pipeline.discover, **SMALL, min_mean_stability=0.999,
                       min_signature_stability=0.999).outputs()
    strict = getattr(strict, "o0", strict)
    assert strict.mean_stability == first_run[0].mean_stability
    assert time.time() - t0 < max(5.0, first_run[1] / 3)


def test_bad_rank_range_is_rejected():
    with pytest.raises(Exception, match="min_rank"):
        flyte.run(pipeline.discover, min_rank=5, max_rank=3)
