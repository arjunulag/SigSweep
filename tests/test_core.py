import numpy as np
import pytest

from sigsweep.channels import MODALITIES, all_channels, modality_blocks
from sigsweep.consensus import consensus, cosine_matrix, match_columns
from sigsweep.evaluate import (RankPolicy, block_normalise, evaluate_labels, match_signatures,
                               reconstruction_metrics, select_rank)
from sigsweep.nmf import kl_divergence, kl_nmf, nnls_refit, poisson_bootstrap
from sigsweep.simulate import SIGNATURES, simulate_cohort


def planted(n_channels=60, n_samples=150, k=3, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.full(n_channels, 0.3), size=k).T
    H = rng.gamma(2.0, 400.0, size=(k, n_samples))
    return W, H, rng.poisson(W @ H).astype(float)


# ---------------------------------------------------------------- channels

def test_channel_layout_matches_the_295_channel_catalog():
    assert {m: len(v) for m, v in MODALITIES.items()} == {"SBS96": 96, "ID83": 83, "CNV84": 84, "SV32": 32}
    ch = all_channels()
    assert len(ch) == len(set(ch)) == 295
    assert ch[0] == "SBS96:A[C>A]A" and ch[96] == "ID83:1:Del:C:0" and ch[-1] == "SV32:non-clustered_trans"
    assert modality_blocks(ch) == {"SBS96": (0, 96), "ID83": (96, 179), "CNV84": (179, 263), "SV32": (263, 295)}


def test_unprefixed_channels_form_one_block():
    assert modality_blocks(["a", "b", "c"]) == {"ALL": (0, 3)}


# ---------------------------------------------------------------- NMF

def test_kl_nmf_recovers_planted_signatures():
    W, _, V = planted()
    fit = kl_nmf(V, 3, seed=1, tol=1e-7)
    _, sims = match_columns(fit.W, W)
    assert sims.min() > 0.97
    assert np.allclose(fit.W.sum(axis=0), 1.0)
    assert fit.converged


def test_kl_nmf_is_deterministic_in_its_seed():
    _, _, V = planted()
    a, b = kl_nmf(V, 3, seed=5, max_iter=300), kl_nmf(V, 3, seed=5, max_iter=300)
    assert np.array_equal(a.W, b.W)


def test_kl_nmf_fit_beats_its_own_starting_point():
    _, _, V = planted()
    short = kl_nmf(V, 3, seed=2, max_iter=20, tol=0)
    long = kl_nmf(V, 3, seed=2, max_iter=400, tol=0)
    assert long.kl < short.kl


def test_kl_nmf_rejects_negative_input():
    with pytest.raises(ValueError):
        kl_nmf(-np.ones((4, 4)), 2, seed=0)


def test_kl_divergence_is_zero_on_exact_fit_and_handles_zeros():
    V = np.array([[0.0, 2.0], [3.0, 0.0]])
    assert kl_divergence(V, V) == pytest.approx(0.0, abs=1e-6)


def test_nnls_refit_recovers_exact_activities():
    W, H, _ = planted()
    assert np.allclose(nnls_refit(W @ H, W), H, rtol=1e-6, atol=1e-6)


def test_poisson_bootstrap_keeps_zeros_and_mean():
    V = np.zeros((10, 2000)); V[0] = 50
    B = poisson_bootstrap(V, np.random.default_rng(0))
    assert B[1:].sum() == 0 and abs(B[0].mean() - 50) < 1


# ---------------------------------------------------------------- consensus

def test_consensus_is_invariant_to_column_order_and_stable():
    W, _, V = planted()
    rng = np.random.default_rng(3)
    reps = []
    for r in range(6):
        fit = kl_nmf(poisson_bootstrap(V, rng), 3, seed=r)
        reps.append(fit.W[:, rng.permutation(3)])          # scramble the order
    cons = consensus(reps)
    _, sims = match_columns(cons.signatures, W)
    assert sims.min() > 0.95
    assert cons.min_stability > 0.8


def test_consensus_of_noise_is_unstable():
    rng = np.random.default_rng(0)
    reps = [rng.dirichlet(np.ones(40), size=4).T for _ in range(6)]
    assert consensus(reps).mean_stability < 0.3


def test_cosine_matrix_identity():
    A = np.random.default_rng(0).random((20, 4))
    assert np.allclose(np.diag(cosine_matrix(A, A)), 1.0)


# ---------------------------------------------------------------- evaluation

def test_select_rank_takes_largest_stable_rank():
    k, why = select_rank([3, 4, 5, 6], [0.9, 0.95, 0.85, 0.6], [0.5, 0.9, 0.1, -0.2], RankPolicy())
    assert k == 4 and "largest rank" in why


def test_select_rank_warns_when_choice_is_the_edge_of_the_range():
    k, why = select_rank([3, 4], [0.9, 0.9], [0.5, 0.5], RankPolicy())
    assert k == 4 and "top of the explored range" in why


def test_select_rank_falls_back_to_most_stable():
    k, why = select_rank([3, 4], [0.5, 0.7], [0.1, 0.2], RankPolicy())
    assert k == 4 and "no rank" in why


def test_evaluate_labels_finds_the_informative_signature():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(40), np.zeros(160)].astype(int)
    props = rng.dirichlet(np.ones(3), size=200)
    props[:40, 1] += 2.0
    props /= props.sum(axis=1, keepdims=True)
    res = evaluate_labels(props, y, ["A", "B", "C"])
    assert res["best_signature"] == "B"
    assert res["logistic_regression"]["auroc"] > 0.9
    assert res["n_pos"] == 40 and res["n_neg"] == 160


def test_block_normalise_gives_each_modality_unit_mass():
    blocks = {"X": (0, 2), "Y": (2, 5)}
    W = np.array([[1.0], [3.0], [10.0], [10.0], [80.0]])
    assert np.allclose(block_normalise(W, blocks)[:, 0], [0.25, 0.75, 0.1, 0.1, 0.8])


def test_match_signatures_pairs_identical_sets():
    rng = np.random.default_rng(1)
    ch = all_channels()
    ref = rng.dirichlet(np.ones(len(ch)), size=4).T
    perm = [2, 0, 3, 1]
    rows = match_signatures(ref[:, perm], ref, list("abcd"), list("ABCD"), modality_blocks(ch))
    assert {(r["found"], r["reference"]) for r in rows} == {("a", "C"), ("b", "A"), ("c", "D"), ("d", "B")}
    assert all(r["cosine"] > 0.999 for r in rows)


def test_reconstruction_metrics_perfect_fit():
    W, H, _ = planted()
    m = reconstruction_metrics(W @ H, W, H)
    assert m["rel_error"] < 1e-12 and m["mean_cosine"] == pytest.approx(1.0)


# ---------------------------------------------------------------- simulator

def test_simulated_cohort_shape_and_labels():
    c = simulate_cohort(n_samples=200, seed=1)
    assert c.V.shape == (295, 200) and c.truth.shape == (295, len(SIGNATURES))
    assert (c.V >= 0).all() and np.allclose(c.truth.sum(axis=0), 1.0)
    assert 0 < c.labels.sum() < 200
    hrd = SIGNATURES.index("HRD")
    assert c.exposures[hrd, c.labels == 1].mean() > 5 * c.exposures[hrd, c.labels == 0].mean()


def test_simulated_cohort_optional_sbs_rescaling():
    c = simulate_cohort(n_samples=50, seed=1, sbs_pseudocounts=10_000)
    assert np.allclose(c.V[:96].sum(axis=0), 10_000, atol=60)
