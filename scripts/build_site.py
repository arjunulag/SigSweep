"""Build the static demo page (site/index.html) from the synthetic cohort.

    python scripts/build_site.py

Runs the default synthetic pipeline (cached after the first time) and writes
its report with a small header linking back to the repo. Only synthetic data
ever goes into the page.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import flyte  # noqa: E402

import pipeline  # noqa: E402

REPO = "https://github.com/arjunulag/SigSweep"

BANNER = f"""
<div style="background:var(--surface-2);border-bottom:1px solid var(--grid);font-size:13px">
  <div style="max-width:1040px;margin:0 auto;padding:10px 24px;display:flex;flex-wrap:wrap;gap:6px 18px;
              justify-content:space-between;color:var(--text-secondary)">
    <span><b style="color:var(--text-primary)">sigsweep</b> &middot; example report from the synthetic
      demo (600 simulated tumours, 6 planted signatures). No real patient data.</span>
    <a href="{REPO}" style="color:var(--series-1);text-decoration:none">Code and write-up on GitHub &rarr;</a>
  </div>
</div>
"""


def main() -> None:
    flyte.init()
    res = flyte.run(pipeline.discover).outputs()
    res = getattr(res, "o0", res)
    out = ROOT / "site"
    out.mkdir(exist_ok=True)
    html = Path(res.report.download_sync(str(out / "report.tmp.html"))).read_text(encoding="utf-8")
    (out / "report.tmp.html").unlink()

    body_open = html.index(">", html.index("<body")) + 1
    html = html[:body_open] + BANNER + html[body_open:]
    html = html.replace("<title>SigSweep: multimodal signature discovery</title>",
                        "<title>sigsweep: example report</title>"
                        '<meta name="description" content="Bootstrapped NMF for multimodal mutational '
                        'signatures: example report on a synthetic cohort.">')
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {out / 'index.html'} (k={res.chosen_rank}, best AUROC {res.best_auroc:.3f})")


if __name__ == "__main__":
    main()
