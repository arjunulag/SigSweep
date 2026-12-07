import numpy as np
import pytest

from sigsweep.catalog import UNLABELLED, Catalog, read_labels, read_matrix, read_signatures


def test_catalog_round_trip(tmp_path):
    cat = Catalog(V=np.arange(6.0).reshape(3, 2), channels=["a", "b", "c"], samples=["s1", "s2"],
                  labels=np.array([1, UNLABELLED]), groups=["g", ""],
                  truth=np.eye(3)[:, :2], truth_names=["T1", "T2"])
    back = Catalog.load(cat.save(tmp_path / "c.npz"))
    assert np.array_equal(back.V, cat.V) and back.samples == cat.samples
    assert back.truth_names == ["T1", "T2"] and back.reference is None
    assert back.digest() == cat.digest()
    assert list(back.labelled) == [True, False]


def test_digest_changes_with_data():
    a = Catalog(V=np.ones((2, 2)), channels=["a", "b"], samples=["x", "y"],
                labels=np.zeros(2, int), groups=["", ""])
    b = Catalog(V=np.ones((2, 2)) * 2, channels=["a", "b"], samples=["x", "y"],
                labels=np.zeros(2, int), groups=["", ""])
    assert a.digest() != b.digest()


def test_read_matrix_and_labels(tmp_path):
    m = tmp_path / "m.tsv"
    m.write_text("ch\tT::1\tT::2\tT::3\nA\t1\t2\t3\nB\t4\t5\t6\nC\t0\t0\t1\n")
    V, ch, samples = read_matrix(m)
    assert V.shape == (3, 3) and ch == ["A", "B", "C"] and samples[0] == "T::1"

    lab = tmp_path / "l.tsv"
    lab.write_text("sample\tlabel\tgroup\nT::3\tTRUE\tOvary\nT::1\tfalse\tBreast\nZ::9\ttrue\tX\n")
    labels, groups = read_labels(lab, samples)
    assert list(labels) == [0, UNLABELLED, 1] and groups == ["Breast", "", "Ovary"]


def test_read_matrix_rejects_negative(tmp_path):
    m = tmp_path / "m.tsv"
    m.write_text("ch\ts1\nA\t-1\n")
    with pytest.raises(ValueError):
        read_matrix(m)


def test_read_signatures_reorders_and_normalises(tmp_path):
    r = tmp_path / "r.tsv"
    r.write_text("MutationType\tX\tY\nB\t1\t3\nA\t1\t1\n")
    W, names = read_signatures(r, ["A", "B"])
    assert names == ["X", "Y"] and np.allclose(W, [[0.5, 0.25], [0.5, 0.75]])
    with pytest.raises(ValueError):
        read_signatures(r, ["A", "B", "C"])
