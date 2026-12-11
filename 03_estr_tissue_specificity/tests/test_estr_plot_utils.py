import os
import sys

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import estr_plot_utils as epu  # noqa: E402


def make_counts():
    rows = []
    for tissue, donors, per_size in [("T1", 100, {"1": (10, 1), "2": (20, 4)}),
                                     ("T2", 200, {"1": (30, 3), "2": (40, 2)})]:
        for size, (estrs, hits) in per_size.items():
            rows.append({"tissue": tissue, "motif_size": size, "eSTRs": estrs, "hits": hits, "donors": donors})
        rows.append({"tissue": tissue, "motif_size": "all", "eSTRs": sum(v[0] for v in per_size.values()),
                     "hits": sum(v[1] for v in per_size.values()), "donors": donors})
    return pl.DataFrame(rows)


def test_pool_default_uses_all_rows():
    d = epu.pool_motifs(make_counts())
    assert d["motif_group"].unique().to_list() == ["all"]
    assert dict(zip(d["tissue"], d["hits"])) == {"T1": 5, "T2": 5}


def test_pool_subset_sums_counts_and_keeps_donors():
    d = epu.pool_motifs(make_counts(), motif_sizes=[2]).sort("tissue")
    assert d["motif_group"].to_list() == ["2", "2"]
    assert d["hits"].to_list() == [4, 2] and d["donors"].to_list() == [100, 200]


def test_ratio_is_taken_after_pooling():
    d = epu._with_ratio(epu.pool_motifs(make_counts(), motif_sizes=[1, 2]), "hits", "eSTRs", "value")
    t1 = d.filter(pl.col("tissue") == "T1")
    assert t1["value"][0] == pytest.approx(5 / 30)  # not mean(1/10, 4/20)


def test_facet_keeps_one_row_per_size():
    d = epu.pool_motifs(make_counts(), motif_sizes=[1, 2], facet=True)
    assert sorted(d["motif_group"].unique().to_list()) == ["1", "2"] and d.height == 4


def test_unknown_motif_size_errors():
    with pytest.raises(ValueError):
        epu.pool_motifs(make_counts(), motif_sizes=[7])


def test_fit_residuals_rejects_constant_value():
    # e.g. hits / eSTRs in the plain-eSTRs run, where hits == eSTRs for every tissue
    d = pl.DataFrame({"value": [1.0, 1.0, 1.0], "donors": [100.0, 200.0, 300.0]})
    with pytest.raises(ValueError, match="constant"):
        epu.fit_residuals(d, "value", ["donors"])


def test_fit_residuals_recovers_exact_linear_relation():
    d = pl.DataFrame({"value": [3.0, 5.0, 7.0, 9.0], "donors": [1.0, 2.0, 3.0, 4.0]})
    out, r2 = epu.fit_residuals(d, "value", ["donors"])
    assert r2 == pytest.approx(1.0)
    assert np.allclose(out["residual"].to_numpy(), 0)
