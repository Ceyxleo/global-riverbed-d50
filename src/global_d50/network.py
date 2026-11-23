"""The HydroRIVERS network as points: one row per river-line vertex, for distances and 0.1 degree maps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .util import INPUT, WORK

GDB = INPUT / "HydroRIVERS_v10.gdb" / "HydroRIVERS_v10.gdb"
POINTS = WORK / "river_points.parquet"


def river_points(chunk: int = 500_000) -> pd.DataFrame:
    """One row per line vertex: HYRIV_ID, lon, lat (built once from the HydroRIVERS gdb, cached in work/)."""

    if POINTS.is_file():
        return pd.read_parquet(POINTS)
    import pyogrio
    import shapely
    from tqdm import tqdm

    parts = []
    for start in tqdm(range(0, 8_500_000, chunk), desc="read geometry", unit="chunk"):
        frame = pyogrio.read_dataframe(GDB, columns=["HYRIV_ID"], skip_features=start, max_features=chunk)
        if not len(frame):
            break
        coords, index = shapely.get_coordinates(frame.geometry, return_index=True)
        parts.append(pd.DataFrame({"HYRIV_ID": frame["HYRIV_ID"].to_numpy()[index],
                                   "lon": coords[:, 0].astype("float32"),
                                   "lat": coords[:, 1].astype("float32")}))
    out = pd.concat(parts, ignore_index=True)
    POINTS.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(POINTS, index=False, compression="zstd")
    return out


def rasterize(points: pd.DataFrame, values: np.ndarray, degrees: float) -> np.ndarray:
    """Median of ``values`` per lat/lon cell; empty cells stay NaN.

    Median rather than "whatever line was drawn last", which is what plotting 8.5M overlapping
    polylines at printable size silently does.
    """

    nx, ny = int(round(360 / degrees)), int(round(180 / degrees))
    col = np.clip(((points["lon"].to_numpy() + 180.0) / degrees).astype("int32"), 0, nx - 1)
    row = np.clip(((90.0 - points["lat"].to_numpy()) / degrees).astype("int32"), 0, ny - 1)
    cell = row.astype("int64") * nx + col

    order = np.argsort(cell, kind="stable")
    cell, values = cell[order], values[order]
    keep = np.isfinite(values)
    cell, values = cell[keep], values[keep]

    grid = np.full(nx * ny, np.nan)
    if not cell.size:
        return grid.reshape(ny, nx)
    starts = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
    for start, end in zip(starts, np.r_[starts[1:], cell.size]):
        grid[cell[start]] = np.median(values[start:end])
    return grid.reshape(ny, nx)
