"""Shared paths, QC reporting, and a small retry helper for the Global D50 pipeline."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Sequence, TypeVar

# Code and data live apart: REPO is this repository (src/global_d50/util.py -> global_d50 -> src -> REPO),
# ROOT is the data directory that holds input/, output/, work/ and model/.  Set GLOBAL_D50_DATA to use
# a data directory elsewhere; every script reads and writes only below ROOT.
REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("GLOBAL_D50_DATA", REPO / "data")).expanduser().resolve()
INPUT = ROOT / "input"
OUTPUT = ROOT / "output"
WORK = ROOT / "work"
QC_DIR = OUTPUT / "qc"

T = TypeVar("T")


def retry(
    fn: Callable[[], T],
    *,
    attempts: int = 4,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    """Call ``fn()``; on a listed exception wait and retry, up to ``attempts`` times.

    This is the whole "light retry" mechanism the pipeline needs: the notebook
    dropped a point the moment a single network call failed, which is what made
    the original CONUS run lose ~50% of its points to transient NLDI errors.
    """

    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except exceptions as error:  # noqa: BLE001 - deliberately broad, re-raised below
            last = error
            if attempt < attempts:
                time.sleep(delay * (backoff ** (attempt - 1)))
    assert last is not None
    raise last


def report_qc(step: str, title: str, lines: Sequence[tuple[str, object]]) -> None:
    """Print this step's QC block and save it for the s08 pipeline summary.

    ``lines`` is an ordered sequence of ``(label, value)``.  A label starting
    with spaces is rendered indented, which is how each step shows the reasons
    that data were filtered out.
    """

    print(f"=== {step} {title} ===")
    width = max((len(label) for label, _ in lines), default=0)
    for label, value in lines:
        shown = f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else value
        print(f"{label.ljust(width)}  {shown}")

    QC_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"step": step, "title": title, "lines": [[label, value] for label, value in lines]}
    (QC_DIR / f"{step}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def load_script(name: str):
    """Import ``scripts/<name>.py`` as a module, so a later step can reuse its functions unchanged."""

    import importlib.util

    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
