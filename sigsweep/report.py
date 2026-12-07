"""Self-contained HTML report (inline SVG, no JS libraries, light + dark mode).

The same HTML is logged to the Flyte report tab of the run and returned as a
file, so it can be opened from the Flyte UI or from ``outputs/`` locally.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field

MOD_SLOT = {"SBS96": 1, "ID83": 2, "CNV84": 3, "SV32": 4, "ALL": 1}

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--grid:#e6e6e3;
--text-primary:#191919;--text-secondary:#666666;--series-1:#257de0;--series-2:#f47230;
--series-3:#00b894;--series-4:#f2a600;--ref:#9c9c9c;--band:#257de014;
--seq-0:#f3f8fe;--seq-1:#cce3fd;--seq-2:#9dc8f7;--seq-3:#6aabf1;--seq-4:#338ced;--seq-5:#2370cd;--seq-6:#1757ac;
--ink-0:#191919;--ink-1:#191919;--ink-2:#191919;--ink-3:#191919;--ink-4:#ffffff;--ink-5:#ffffff;--ink-6:#ffffff}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222222;--grid:#333333;--text-primary:#efefef;--text-secondary:#9c9c9c;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--ref:#666666;--band:#338ced22;
--seq-0:#1e2632;--seq-1:#0e3d7e;--seq-2:#0f4a96;--seq-3:#1b64be;--seq-4:#2370cd;--seq-5:#338ced;--seq-6:#6aabf1;--ink-0:#efefef;--ink-1:#ffffff;--ink-2:#ffffff;--ink-3:#ffffff;--ink-4:#ffffff;--ink-5:#191919;--ink-6:#191919}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222222;--grid:#333333;
--text-primary:#efefef;--text-secondary:#9c9c9c;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;
--series-4:#d28e05;--ref:#666666;--band:#338ced22;--seq-0:#1e2632;--seq-1:#0e3d7e;--seq-2:#0f4a96;
--seq-3:#1b64be;--seq-4:#2370cd;--seq-5:#338ced;--seq-6:#6aabf1;--ink-0:#efefef;--ink-1:#ffffff;--ink-2:#ffffff;--ink-3:#ffffff;--ink-4:#ffffff;--ink-5:#191919;--ink-6:#191919}
.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
max-width:1040px;margin:0 auto;padding:28px 24px 48px}
.viz-root h1{font-size:24px;margin:0 0 4px}.viz-root h2{font-size:18px;margin:36px 0 6px}
.viz-root h3{font-size:14px;margin:0 0 2px}.viz-root p{margin:4px 0 12px}
.muted{color:var(--text-secondary)}
.tiles{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0 4px}
.tile{background:var(--surface-2);border-radius:8px;padding:10px 14px;min-width:120px}
.tile .label{color:var(--text-secondary);font-size:12px}.tile .value{font-size:22px;font-weight:600}
.row{display:flex;flex-wrap:wrap;gap:24px}.row>div{flex:1 1 440px}
svg text{fill:var(--text-secondary);font-size:11px}svg .strong{fill:var(--text-primary)}
svg .grid{stroke:var(--grid);stroke-width:1}
svg .hit:hover{opacity:.75}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin:2px 0 6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.legend i.line{height:2px;width:14px;border-radius:1px;vertical-align:3px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--grid);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:500}
td.heat{text-align:center}
.sig{margin:18px 0 6px}
details{margin-top:6px}summary{cursor:pointer;color:var(--text-secondary)}
code{background:var(--surface-2);padding:1px 5px;border-radius:4px}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _fmt(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def _p(x: float) -> str:
    return "&lt;1e-300" if x == 0 else (f"{x:.1e}" if x < 1e-3 else f"{x:.3f}")


@dataclass
class ReportData:
    title: str
    source_note: str
    n_channels: int
    n_samples: int
    n_labelled: int
    n_pos: int
    ranks: list[int]
    mean_stability: list[float]
    min_stability: list[float]
    rel_error: list[float]
    mean_cosine: list[float]
    chosen_rank: int
    reason: str
    n_fits: int
    signature_names: list[str]
    signatures: list[list[float]]           # channels x k
    channels: list[str]
    stability: list[float]
    label_rows: list[dict] = field(default_factory=list)
    best_signature: str | None = None
    best_roc: list[tuple[float, float]] = field(default_factory=list)
    lr_auroc: float | None = None
    lr_roc: list[tuple[float, float]] = field(default_factory=list)
    truth_matches: list[dict] = field(default_factory=list)
    reference_matches: list[dict] = field(default_factory=list)
    group_names: list[str] = field(default_factory=list)
    group_sizes: list[int] = field(default_factory=list)
    group_means: list[list[float]] = field(default_factory=list)   # groups x k
    params: dict = field(default_factory=dict)


# ------------------------------------------------------------------ SVG helpers

def _line_chart(xs, series, *, ymin, ymax, width=480, height=230, yfmt="{:.1f}",
                highlight_x=None, hline=None, xlabel="", yticks=5):
    """series: list of (name, slot, values). One y-axis, ticks on round steps."""
    span = max(ymax - ymin, 1e-9)
    step = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 1e9) if span / s <= 6)
    ymin, ymax = math.floor(ymin / step + 1e-9) * step, math.ceil(ymax / step - 1e-9) * step
    yticks = max(1, round((ymax - ymin) / step))
    L, R, T, B = 44, 96, 12, 34
    pw, ph = width - L - R, height - T - B
    x0, x1 = min(xs), max(xs)
    sx = lambda x: L + (pw * (x - x0) / (x1 - x0) if x1 > x0 else pw / 2)  # noqa: E731
    sy = lambda y: T + ph * (1 - (y - ymin) / (ymax - ymin))              # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    if highlight_x is not None:
        step = pw / max(len(xs) - 1, 1)
        out.append(f'<rect x="{sx(highlight_x) - step / 2:.1f}" y="{T}" width="{step:.1f}" '
                   f'height="{ph}" fill="var(--band)"/>')
    for i in range(yticks + 1):
        v = ymin + (ymax - ymin) * i / yticks
        y = sy(v)
        out.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{yfmt.format(v)}</text>')
    for x in xs:
        out.append(f'<text x="{sx(x):.1f}" y="{T + ph + 16}" text-anchor="middle">{x}</text>')
    if xlabel:
        out.append(f'<text x="{L + pw / 2:.1f}" y="{height - 2}" text-anchor="middle">{_e(xlabel)}</text>')
    if hline is not None:
        val, label = hline
        out.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(val):.1f}" y2="{sy(val):.1f}" '
                   f'stroke="var(--ref)" stroke-width="1"/>')
        out.append(f'<text x="{L + 4}" y="{sy(val) - 5:.1f}">{_e(label)}</text>')
    for name, slot, vals in series:
        pts = [(sx(x), sy(min(max(v, ymin), ymax))) for x, v in zip(xs, vals)]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="var(--series-{slot})" stroke-width="2" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        for (px, py), x, v in zip(pts, xs, vals):
            out.append(f'<g class="hit"><circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="transparent"/>'
                       f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="var(--series-{slot})" '
                       f'stroke="var(--surface-1)" stroke-width="2"/>'
                       f'<title>{_e(name)}, k={x}: {v:.3f}</title></g>')
    # Direct end-labels only when they cannot collide; the legend always carries identity.
    ends = sorted(sy(min(max(vals[-1], ymin), ymax)) for _, _, vals in series)
    if len(series) <= 4 and all(b - a >= 14 for a, b in zip(ends, ends[1:])):
        for name, _slot, vals in series:
            ly = sy(min(max(vals[-1], ymin), ymax))
            out.append(f'<text class="strong" x="{sx(xs[-1]) + 8:.1f}" y="{ly + 4:.1f}">{_e(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def _roc_chart(curves, width=420, height=320):
    """curves: list of (name, slot, points). Square plot with chance diagonal."""
    L, R, T, B = 44, 16, 12, 38
    side = min(width - L - R, height - T - B)
    sx = lambda x: L + side * x          # noqa: E731
    sy = lambda y: T + side * (1 - y)    # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px" role="img">']
    for i in range(6):
        v = i / 5
        out.append(f'<line class="grid" x1="{L}" x2="{L + side}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>')
        out.append(f'<text x="{L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
        out.append(f'<text x="{sx(v):.1f}" y="{T + side + 16}" text-anchor="middle">{v:.1f}</text>')
    out.append(f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" stroke="var(--ref)" stroke-width="1"/>')
    out.append(f'<text x="{L + side / 2:.1f}" y="{height - 4}" text-anchor="middle">False positive rate</text>')
    out.append(f'<text transform="translate(12,{T + side / 2:.1f}) rotate(-90)" text-anchor="middle">'
               f'True positive rate</text>')
    for name, slot, pts in curves:
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="var(--series-{slot})" stroke-width="2" '
                   f'stroke-linejoin="round"><title>{_e(name)}</title></path>')
    out.append("</svg>")
    return "".join(out)


def _profile_chart(values, channels, width=1000, height=120):
    """One signature: four modality panels side by side, widths proportional to
    channel count, each panel scaled to its own maximum (bar heights compare
    within a modality, not across)."""
    from .channels import modality_blocks

    blocks = modality_blocks(channels)
    n = len(channels)
    gap, T, B = 14, 16, 4
    usable = width - gap * (len(blocks) - 1)
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    x = 0.0
    for mod, (a, b) in blocks.items():
        w = usable * (b - a) / n
        vals = values[a:b]
        total = sum(vals) or 1.0
        vmax = max(vals) or 1.0
        bw = w / (b - a)
        ph = height - T - B
        out.append(f'<text x="{x:.1f}" y="11" class="strong">{mod}</text>')
        out.append(f'<text x="{x + w:.1f}" y="11" text-anchor="end">{100 * total:.0f}% of mass</text>')
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x + w:.1f}" y1="{T + ph}" y2="{T + ph}"/>')
        for i, v in enumerate(vals):
            h = ph * v / vmax
            bx = x + i * bw
            out.append(f'<rect class="hit" x="{bx + 0.25:.2f}" y="{T + ph - h:.2f}" width="{max(bw - 0.5, 0.6):.2f}" '
                       f'height="{max(h, 0):.2f}" fill="var(--series-{MOD_SLOT.get(mod, 1)})">'
                       f'<title>{_e(channels[a + i])}: {100 * v / total:.2f}% of {mod}</title></rect>')
        x += w + gap
    out.append("</svg>")
    return "".join(out)


def _heat_cell(v: float, vmax: float) -> str:
    step = 0 if vmax <= 0 else min(6, int(round(6 * v / vmax)))
    return (f'<td class="heat" style="background:var(--seq-{step});color:var(--ink-{step})" '
            f'title="{100 * v:.1f}% mean share">{100 * v:.0f}%</td>')


# ------------------------------------------------------------------ document

def render_html(d: ReportData) -> str:
    k = d.chosen_rank
    best_auc = max((r["auroc"] for r in d.label_rows), default=None)
    tiles = [("Tumours", f"{d.n_samples:,}"), ("Channels", f"{d.n_channels}"),
             ("NMF fits", f"{d.n_fits:,}"), ("Signatures found", f"{k}")]
    if d.n_labelled:
        tiles.append(("Labelled (positive)", f"{d.n_labelled:,} ({d.n_pos})"))
    if best_auc is not None:
        tiles.append(("Best single-signature AUROC", f"{best_auc:.3f}"))
    if d.lr_auroc is not None:
        tiles.append(("Cross-validated LR AUROC", f"{d.lr_auroc:.3f}"))

    h = [f'<div class="viz-root"><style>{CSS}</style>',
         f"<h1>{_e(d.title)}</h1><p class='muted'>{_e(d.source_note)}</p>",
         '<div class="tiles">' + "".join(
             f'<div class="tile"><div class="label">{_e(a)}</div><div class="value">{_e(b)}</div></div>'
             for a, b in tiles) + "</div>"]

    # --- rank selection
    err_max = max(d.rel_error) * 1.1 if d.rel_error else 1
    h.append("<h2>Choosing the number of signatures</h2>")
    h.append(f"<p>Each rank was fitted to Poisson-resampled copies of the catalog. "
             f"<b>Stability</b> is the silhouette of the replicate signatures around their consensus: "
             f"1 means every bootstrap found the same signature. Selected <b>k = {k}</b>: {_e(d.reason)}.</p>")
    h.append('<div class="row"><div><h3>Stability</h3>'
             '<div class="legend"><span><i class="line" style="background:var(--series-1)"></i>Mean over signatures</span>'
             '<span><i class="line" style="background:var(--series-2)"></i>Least stable signature</span></div>'
             + _line_chart(d.ranks, [("Mean", 1, d.mean_stability), ("Minimum", 2, d.min_stability)],
                           ymin=min(0.0, min(d.min_stability)), ymax=1.0, yfmt="{:.1f}", highlight_x=k,
                           hline=(float(d.params.get("min_mean_stability", 0.8)), "threshold"),
                           xlabel="Number of signatures (k)")
             + '</div><div><h3>Reconstruction error</h3><p class="muted" style="margin:2px 0 6px">'
               '‖V − WH‖ / ‖V‖ after NNLS refit of the consensus signatures</p>'
             + _line_chart(d.ranks, [("Relative error", 1, d.rel_error)], ymin=0, ymax=err_max,
                           yfmt="{:.2f}", highlight_x=k, xlabel="Number of signatures (k)")
             + "</div></div>")
    h.append("<details><summary>Table view</summary><table><tr><th>k</th><th>Mean stability</th>"
             "<th>Min stability</th><th>Relative error</th><th>Mean sample cosine</th></tr>" + "".join(
                 f"<tr><td>{r}{' (selected)' if r == k else ''}</td><td>{_fmt(a)}</td><td>{_fmt(b)}</td>"
                 f"<td>{_fmt(c, 4)}</td><td>{_fmt(e, 4)}</td></tr>"
                 for r, a, b, c, e in zip(d.ranks, d.mean_stability, d.min_stability, d.rel_error, d.mean_cosine))
             + "</table></details>")

    # --- signatures
    by_found_truth = {m["found"]: m for m in d.truth_matches}
    by_found_ref = {m["found"]: m for m in d.reference_matches}
    by_sig_label = {r["signature"]: r for r in d.label_rows}
    h.append(f"<h2>The {k} signatures</h2>")
    h.append('<p>Each panel is one modality, scaled to its own largest channel. The label on the right of each '
             'panel is the share of the signature\'s mutations that fall in that modality. Hover a bar for its channel.</p>')
    h.append('<div class="legend">' + "".join(
        f'<span><i style="background:var(--series-{s})"></i>{m}</span>'
        for m, s in MOD_SLOT.items() if m != "ALL" and any(c.startswith(m + ":") for c in d.channels)) + "</div>")
    for i, name in enumerate(d.signature_names):
        notes = [f"stability {d.stability[i]:.2f}"]
        if name in by_sig_label:
            notes.append(f"label AUROC {by_sig_label[name]['auroc']:.3f}")
        if name in by_found_truth:
            m = by_found_truth[name]
            notes.append(f"planted “{m['reference']}” recovered at cosine {m['cosine']:.3f}")
        if name in by_found_ref:
            m = by_found_ref[name]
            notes.append(f"closest reference {m['reference']} (cosine {m['cosine']:.3f})")
        col = [row[i] for row in d.signatures]
        h.append(f'<div class="sig"><h3>{_e(name)}</h3><p class="muted" style="margin:0 0 4px">'
                 f'{_e(" · ".join(notes))}</p>{_profile_chart(col, d.channels)}</div>')

    # --- label evaluation
    if d.label_rows:
        h.append("<h2>Does a signature predict the label?</h2>")
        h.append(f"<p>{d.n_labelled:,} labelled tumours ({d.n_pos} positive). Each signature's share of a "
                 f"tumour's activity is used as a score. The logistic regression uses all {k} shares and is "
                 f"scored out-of-fold with stratified 5-fold cross-validation.</p>")
        rows = "".join(
            f"<tr><td>{_e(r['signature'])}{' (best)' if r['signature'] == d.best_signature else ''}</td>"
            f"<td>{r['auroc']:.3f}</td><td>{r['auprc']:.3f}</td><td>{_p(r['mann_whitney_p'])}</td>"
            f"<td>{100 * r['median_pos']:.1f}%</td><td>{100 * r['median_neg']:.1f}%</td></tr>"
            for r in d.label_rows)
        table = ("<table><tr><th>Signature</th><th>AUROC</th><th>AUPRC</th><th>Mann-Whitney p</th>"
                 "<th>Median share, positive</th><th>Median share, negative</th></tr>" + rows + "</table>")
        curves = [(f"{d.best_signature} alone", 1, d.best_roc)]
        legend = (f'<span><i class="line" style="background:var(--series-1)"></i>'
                  f'{_e(d.best_signature)} alone</span>')
        if d.lr_roc:
            curves.append(("Logistic regression (CV)", 2, d.lr_roc))
            legend += ('<span><i class="line" style="background:var(--series-2)"></i>'
                       f'Logistic regression, out-of-fold (AUROC {d.lr_auroc:.3f})</span>')
        legend += '<span><i class="line" style="background:var(--ref)"></i>Chance</span>'
        h.append(f'<div class="row"><div>{table}</div><div style="flex:0 1 420px"><h3>ROC</h3>'
                 f'<div class="legend">{legend}</div>{_roc_chart(curves)}</div></div>')

    # --- groups
    if d.group_names:
        h.append("<h2>Signature activity by group</h2>")
        h.append("<p>Mean share of each tumour's activity, per group. Darker means a larger share.</p>")
        vmax = max(max(r) for r in d.group_means) if d.group_means else 1
        h.append("<table><tr><th>Group</th><th>n</th>" + "".join(f"<th>{_e(s)}</th>" for s in d.signature_names)
                 + "</tr>" + "".join(
                     f"<tr><td>{_e(g)}</td><td>{n}</td>" + "".join(_heat_cell(v, vmax) for v in row) + "</tr>"
                     for g, n, row in zip(d.group_names, d.group_sizes, d.group_means)) + "</table>")

    # --- matches
    for title, rows, blurb in (
        ("Recovery of the planted signatures", d.truth_matches,
         "Synthetic cohort only: each planted signature paired one-to-one with a discovered one. "
         "Cosine is computed after normalising each modality block, so all four modalities count equally."),
        ("Comparison with reference signatures", d.reference_matches,
         "One-to-one pairing with the supplied reference set (modality-block-normalised cosine)."),
    ):
        if not rows:
            continue
        mods = list(rows[0]["per_modality"])
        h.append(f"<h2>{title}</h2><p>{blurb}</p><table><tr><th>Discovered</th><th>Paired with</th><th>Cosine</th>"
                 + "".join(f"<th>{_e(m)}</th>" for m in mods) + "</tr>" + "".join(
                     f"<tr><td>{_e(r['found'])}</td><td>{_e(r['reference'])}</td><td>{r['cosine']:.3f}</td>"
                     + "".join(f"<td>{r['per_modality'][m]:.3f}</td>" for m in mods) + "</tr>" for r in rows)
                 + "</table>")

    h.append("<h2>Run parameters</h2><table>" + "".join(
        f"<tr><td>{_e(a)}</td><td><code>{_e(b)}</code></td></tr>" for a, b in d.params.items()) + "</table>")
    h.append("</div>")
    return "".join(h)


def render_document(d: ReportData) -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{_e(d.title)}</title></head>"
            # The body carries the theme tokens too, so the page margins match the surface.
            f'<body class="viz-root" style="max-width:none;margin:0;padding:0;min-height:100vh">'
            f"{render_html(d)}</body></html>")
