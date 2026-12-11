"""Plotting helpers for estr_specificity.py runs (data/eSTRs/runs/<run_id>/counts.tsv).

Each tissue row of counts.tsv is joined with its GTEx donor count (column `donors`), so any
counts.tsv column or `donors` can be used as a plotted or regression variable.

Motif sizes: by default (facet=False) the selected motif sizes are pooled into one value per
tissue by summing counts; motif_sizes=None pools everything (the pipeline's "all" rows).
facet=True draws one panel per motif size instead. Ratios (divisor_column) are taken after
pooling, so a pooled proportion is sum(numerator) / sum(divisor).

    from estr_plot_utils import plot_scatter_by_tissue, plot_bar_by_tissue
    fig, data = plot_scatter_by_tissue(run_dir, x="donors", y="hits")
    fig, data = plot_bar_by_tissue(run_dir, "hits", regression_vars=["donors"], divisor_column="eSTRs")
"""

import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Bbox

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DONORS_PATH = os.path.join(REPO, "data", "eSTRs", "gtex_tissue_sample_sizes.tsv")
ALL_MOTIFS = "all"
ALL_TISSUES = "ALL"

SERIES = "#2a78d6"
ABOVE = "#2a78d6"
BELOW = "#e34948"
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
LEADER = "#9a9893"
MARKER_R_PX = 5.5



# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_counts(run_dir, donors_path=DEFAULT_DONORS_PATH):
    """Per tissue x motif_size counts for a run (cross-tissue ALL rows dropped), with a `donors` column."""
    counts = pl.read_csv(os.path.join(run_dir, "counts.tsv"), separator="\t",
                         schema_overrides={"motif_size": pl.Utf8})
    counts = counts.filter(pl.col("tissue") != ALL_TISSUES)
    donors = pl.read_csv(donors_path, separator="\t").select(
        pl.col("tissue"), pl.col("sample_size").alias("donors"))
    counts = counts.join(donors, on="tissue", how="left")
    missing = counts.filter(pl.col("donors").is_null())["tissue"].unique().to_list()
    if missing:
        raise ValueError(f"No donor count for tissues: {missing}")
    return counts


def run_id_of(run_dir):
    path = os.path.join(run_dir, "params.resolved.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f).get("run_id", os.path.basename(os.path.normpath(run_dir)))
    return os.path.basename(os.path.normpath(run_dir))


def pool_motifs(counts, motif_sizes=None, facet=False):
    """One row per tissue x motif_group. Pools selected sizes (sums counts) unless facet=True."""
    sizes = sorted(int(s) for s in counts["motif_size"].unique() if s != ALL_MOTIFS)
    selected = sizes if motif_sizes is None else sorted(int(s) for s in motif_sizes)
    bad = set(selected) - set(sizes)
    if bad:
        raise ValueError(f"motif_sizes {sorted(bad)} not in run (available: {sizes})")

    if facet:
        return (counts.filter(pl.col("motif_size").is_in([str(s) for s in selected]))
                .rename({"motif_size": "motif_group"}))
    if motif_sizes is None:
        return counts.filter(pl.col("motif_size") == ALL_MOTIFS).rename({"motif_size": "motif_group"})

    numeric = [c for c, t in counts.schema.items() if t.is_numeric() and c != "donors"]
    return (counts.filter(pl.col("motif_size").is_in([str(s) for s in selected]))
            .group_by("tissue")
            .agg([pl.col(c).sum() for c in numeric] + [pl.col("donors").first()])
            .with_columns(pl.lit("+".join(str(s) for s in selected)).alias("motif_group")))


def _require_columns(df, cols):
    missing = [c for c in cols if c is not None and c not in df.columns]
    if missing:
        raise ValueError(f"Unknown columns {missing}; available: {df.columns}")


def _with_ratio(df, column, divisor_column, out_name):
    if divisor_column is None:
        return df.with_columns(pl.col(column).cast(pl.Float64).alias(out_name))
    return df.with_columns(
        pl.when(pl.col(divisor_column) > 0)
        .then(pl.col(column) / pl.col(divisor_column))
        .otherwise(None).alias(out_name))


def fit_residuals(df, value_col, regression_vars):
    """OLS of value_col on regression_vars (with intercept); adds fitted and residual columns, returns R^2."""
    y = df[value_col].to_numpy().astype(float)
    if np.allclose(y, y[0]):
        raise ValueError(
            f"'{value_col}' is constant ({y[0]:g}) across tissues, so there is nothing to regress. "
            "This happens e.g. for hits / eSTRs in a run whose criterion is plain eSTRs (hits == eSTRs).")
    X = np.column_stack([np.ones(len(df))] + [df[v].to_numpy().astype(float) for v in regression_vars])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    resid = y - fitted
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return df.with_columns(pl.Series("fitted", fitted), pl.Series("residual", resid)), r2


# ----------------------------------------------------------------------------
# Label placement for scatter plots
# ----------------------------------------------------------------------------

def _overlap(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(w, 0) * max(h, 0)


def _seg_point_dist(p, a, b):
    ab, ap = b - a, p - a
    t = np.clip(ap @ ab / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def _segments_cross(p1, p2, q1, q2):
    def orient(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return (orient(p1, p2, q1) * orient(p1, p2, q2) < 0) and (orient(q1, q2, p1) * orient(q1, q2, p2) < 0)


def place_labels(ax, xs, ys, labels):
    """Greedy label placement with leader lines: avoids label/label, label/point and leader/point collisions."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    axbox = ax.get_window_extent(renderer)
    pad = 3

    texts = [ax.text(0, 0, lab, fontsize=9, alpha=0) for lab in labels]
    sizes = [(t.get_window_extent(renderer).width, t.get_window_extent(renderer).height) for t in texts]
    for t in texts:
        t.remove()

    # most crowded points first: they have the fewest good options
    dists = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(len(pts)) * 1e9
    order = np.argsort(dists.min(axis=1))

    placed_boxes, placed_leaders = [], []
    inv = ax.transData.inverted()
    for i in order:
        w, h = sizes[i]
        best = None
        for r in [26, 38, 52, 68, 88, 112, 140]:
            for ang in range(0, 360, 15):
                a = math.radians(ang)
                anchor = pts[i] + r * np.array([math.cos(a), math.sin(a)])
                x0 = anchor[0] - w * (0.5 - 0.5 * math.cos(a))
                y0 = anchor[1] - h * (0.5 - 0.5 * math.sin(a))
                box = Bbox.from_bounds(x0 - pad, y0 - pad, w + 2 * pad, h + 2 * pad)
                cost = 0.0
                if box.x0 < axbox.x0 or box.x1 > axbox.x1 or box.y0 < axbox.y0 or box.y1 > axbox.y1:
                    cost += 1e6
                cost += sum(_overlap(box, b) for b in placed_boxes) * 100
                for j, p in enumerate(pts):
                    # wider berth from other tissues' points so a label never reads as theirs
                    m = MARKER_R_PX + (2 if j == i else 14)
                    cost += _overlap(box, Bbox.from_bounds(p[0] - m, p[1] - m, 2 * m, 2 * m)) * 200
                    if j != i and _seg_point_dist(p, pts[i], anchor) < MARKER_R_PX + 3:
                        cost += 5e4
                for la, lb in placed_leaders:
                    if _segments_cross(pts[i], anchor, la, lb):
                        cost += 5e4
                cost += r * 2
                if best is None or cost < best[0]:
                    best = (cost, box, anchor, x0, y0)
        _, box, anchor, x0, y0 = best
        placed_boxes.append(box)
        placed_leaders.append((pts[i], anchor))
        tx, ty = inv.transform((x0, y0))
        ax.text(tx, ty, labels[i], fontsize=9, color=TEXT, ha="left", va="bottom", zorder=4)
        lx, ly = inv.transform(anchor)
        ax.plot([xs[i], lx], [ys[i], ly], color=LEADER, lw=0.8, zorder=1)


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def _label(column, divisor_column):
    return column if divisor_column is None else f"{column} / {divisor_column}"


def _motif_title(group):
    return "all motif sizes" if group == ALL_MOTIFS else f"motif size {group}"


def _groups(data):
    return sorted(data["motif_group"].unique().to_list(), key=lambda g: (len(g), g))


def _new_figure(n_panels, panel_size):
    """Styled figure with one row of panels. Styling is applied to the objects directly: wrapping figure
    creation in plt.rc_context would restore rcParams['interactive'] on exit, which in a fresh Jupyter
    kernel switches inline display off for every later figure."""
    fig, axes = plt.subplots(1, n_panels, figsize=(panel_size[0] * n_panels, panel_size[1]),
                             constrained_layout=True, squeeze=False)
    fig.set_facecolor(SURFACE)
    for ax in axes[0]:
        ax.set_facecolor(SURFACE)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.tick_params(colors=TEXT_2)
        ax.xaxis.label.set_color(TEXT_2)
        ax.yaxis.label.set_color(TEXT_2)
        ax.title.set_color(TEXT)
    return fig, axes[0]


def _style_axes(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def _save(fig, save_path):
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=200)


def plot_scatter_by_tissue(run_dir, x, y, motif_sizes=None, facet=False, divisor_column=None,
                           title=None, save_path=None, donors_path=DEFAULT_DONORS_PATH):
    """Labeled scatter of x vs y (optionally y / divisor_column), one point per tissue.

    Returns (fig, data) where data has tissue, motif_group, x, y per plotted point.
    """
    counts = load_counts(run_dir, donors_path)
    _require_columns(counts, [x, y, divisor_column])
    data = _with_ratio(pool_motifs(counts, motif_sizes, facet), y, divisor_column, "y")
    data = (data.with_columns(pl.col(x).cast(pl.Float64).alias("x"))
            .select("tissue", "motif_group", "x", "y").drop_nulls().sort("motif_group", "tissue"))
    groups = _groups(data)

    fig, axes = _new_figure(len(groups), (7, 7))
    for ax, group in zip(axes, groups):
        d = data.filter(pl.col("motif_group") == group)
        xs, ys = d["x"].to_numpy(), d["y"].to_numpy()
        _style_axes(ax)
        ax.scatter(xs, ys, s=(2 * MARKER_R_PX) ** 2, color=SERIES, edgecolor=SURFACE, linewidth=2, zorder=3)
        xpad, ypad = np.ptp(xs) * 0.22 or 1, np.ptp(ys) * 0.28 or 1
        ax.set_xlim(xs.min() - xpad, xs.max() + xpad)
        ax.set_ylim(max(0, ys.min() - ypad), ys.max() + ypad)
        if divisor_column is not None:
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel(x)
        ax.set_ylabel(_label(y, divisor_column))
        r = np.corrcoef(xs, ys)[0, 1] if len(xs) > 2 else float("nan")
        ax.set_title(f"{_motif_title(group)}  ·  Pearson r = {r:.2f}", loc="left", fontsize=11)
    fig.suptitle(title or f"{_label(y, divisor_column)} vs {x}  ·  {run_id_of(run_dir)}",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.canvas.draw()
    for ax, group in zip(axes, groups):
        d = data.filter(pl.col("motif_group") == group)
        place_labels(ax, d["x"].to_numpy(), d["y"].to_numpy(), d["tissue"].to_list())
    _save(fig, save_path)
    fig.show()
    return fig, data


def plot_bar_by_tissue(run_dir, plot_var, regression_vars=(), motif_sizes=None, facet=False,
                       divisor_column=None, title=None, save_path=None, donors_path=DEFAULT_DONORS_PATH):
    """Horizontal bars per tissue of plot_var (optionally / divisor_column).

    With regression_vars, fits plot_var ~ regression_vars by OLS within each panel and plots residuals.
    Returns (fig, data) where data has tissue, motif_group, value, and (if regressing) fitted, residual, r2.
    """
    regression_vars = list(regression_vars)
    counts = load_counts(run_dir, donors_path)
    _require_columns(counts, [plot_var, divisor_column, *regression_vars])
    data = _with_ratio(pool_motifs(counts, motif_sizes, facet), plot_var, divisor_column, "value")
    data = data.select("tissue", "motif_group", "value", *regression_vars).drop_nulls()

    groups = _groups(data)
    panels = []
    for group in groups:
        d = data.filter(pl.col("motif_group") == group)
        if regression_vars:
            try:
                d, r2 = fit_residuals(d, "value", regression_vars)
            except ValueError as e:
                raise ValueError(f"{_label(plot_var, divisor_column)} ({_motif_title(group)}) in "
                                 f"{run_id_of(run_dir)}: {e}") from None
            d = d.with_columns(pl.lit(r2).alias("r2"))
        panels.append(d)
    data = pl.concat(panels, how="vertical_relaxed")
    bar_col = "residual" if regression_vars else "value"
    value_label = _label(plot_var, divisor_column)

    fig, axes = _new_figure(len(groups), (7.5, 6.5))
    for ax, group, d in zip(axes, groups, panels):
        d = d.sort(bar_col)
        vals = d[bar_col].to_numpy()
        if regression_vars:
            ax.barh(d["tissue"].to_list(), vals, height=0.65, color=np.where(vals >= 0, ABOVE, BELOW))
            ax.axvline(0, color=LEADER, lw=1)
            lim = np.abs(vals).max() * 1.1
            ax.set_xlim(-lim, lim)
            ax.set_xlabel(f"Residual of {value_label}   ← below trend  |  above trend →")
            sub = f"regressed on {' + '.join(regression_vars)}  ·  R² = {d['r2'][0]:.2f}"
        else:
            ax.barh(d["tissue"].to_list(), vals, height=0.65, color=SERIES)
            ax.set_xlabel(value_label)
            sub = ""
        if divisor_column is not None:
            ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        _style_axes(ax, grid_axis="x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=TEXT)
        ax.set_ylim(-0.6, len(d) - 0.4)
        ax.set_title(f"{_motif_title(group)}" + (f"\n{sub}" if sub else ""), loc="left", fontsize=10.5)
    fig.suptitle(title or f"{value_label}  ·  {run_id_of(run_dir)}", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    _save(fig, save_path)
    fig.show()
    return fig, data
