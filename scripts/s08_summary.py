"""Step 08 - one summary of the whole pipeline.

Every step writes its counts to ``output/qc/<step>.json`` while it runs.  This
collects them, in order, into a single readable report: how much data each step
started with, what was filtered out and why, and what it produced.

Product:  output/pipeline_summary.txt
Run:      python scripts/s08_summary.py
"""

from __future__ import annotations

import json
from datetime import datetime

from global_d50.util import OUTPUT, QC_DIR

PRODUCT = OUTPUT / "pipeline_summary.txt"


def main() -> None:
    files = sorted(QC_DIR.glob("s*.json")) if QC_DIR.is_dir() else []
    if not files:
        raise FileNotFoundError(
            f"No QC files under {QC_DIR}. Run scripts/s00_download_usgs.py ... s07_merge_all.py first."
        )

    out: list[str] = [
        "GLOBAL D50 PIPELINE - RUN SUMMARY",
        f"generated {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M')}",
        "",
        "Each block: what the step started from, what it filtered out (indented),",
        "and what it produced. Steps missing below simply were not run.",
        "",
    ]

    for path in files:
        report = json.loads(path.read_text(encoding="utf-8"))
        lines = report["lines"]
        width = max((len(label) for label, _ in lines), default=0)
        out.append("=" * 78)
        out.append(f"{report['step'].upper()}  {report['title']}")
        out.append("=" * 78)
        for label, value in lines:
            shown = f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else value
            out.append(f"  {label.ljust(width)}  {shown}")
        out.append("")

    text = "\n".join(out)
    PRODUCT.parent.mkdir(parents=True, exist_ok=True)
    PRODUCT.write_text(text, encoding="utf-8")
    print(text)
    print(f"-> wrote {PRODUCT.relative_to(OUTPUT.parent)}")


if __name__ == "__main__":
    main()
