"""Convert the RiverATLAS v1.0 file geodatabase into the parquet the pipeline reads (input/RiverATLAS_v10.parquet).

RiverATLAS v1.0 (Linke et al., 2019) is not redistributed with this code or its data record.  Download
"RiverATLAS_Data_v10.gdb.zip" from https://www.hydrosheds.org/hydroatlas (CC BY 4.0), unzip it, and run
this once.  It copies every attribute of the layer unchanged, plus the geometry as WKB (GeoParquet), in
chunks, so it needs little memory; about 2 GB are written.  The attribute types are those of the
geodatabase; s05 reads the geometry column as WKB.

Run:  python scripts/prepare_riveratlas.py /path/to/RiverATLAS_v10.gdb          (about 10-20 minutes)
      python scripts/prepare_riveratlas.py /path/to/RiverATLAS_v10.gdb --layer RiverATLAS_v10 --out other.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio
from tqdm import tqdm

from global_d50.modeling import RIVERATLAS

CHUNK = 500_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gdb", type=Path, help="the unzipped RiverATLAS_v10.gdb folder")
    parser.add_argument("--layer", default="RiverATLAS_v10")
    parser.add_argument("--out", type=Path, default=RIVERATLAS)
    parser.add_argument("--max-rows", type=int, help="stop after this many rows (for a quick test)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total = pyogrio.read_info(args.gdb, layer=args.layer)["features"]
    if args.max_rows:
        total = min(total, args.max_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for start in tqdm(range(0, total, CHUNK), desc=args.layer, unit="chunk"):
        frame = pyogrio.read_dataframe(args.gdb, layer=args.layer, skip_features=start,
                                       max_features=min(CHUNK, total - start))
        table = pa.Table.from_pandas(frame.to_wkb(), preserve_index=False)  # geometry as WKB bytes
        if writer is None:
            geo = {"version": "1.0.0", "primary_column": "geometry",
                   "columns": {"geometry": {"encoding": "WKB", "geometry_types": [], "crs": frame.crs.to_json_dict()}}}
            schema = table.schema.with_metadata({**(table.schema.metadata or {}), b"geo": json.dumps(geo).encode()})
            writer = pq.ParquetWriter(args.out, schema, compression="snappy")
        writer.write_table(table.cast(writer.schema))
    writer.close()
    rows = pq.ParquetFile(args.out).metadata.num_rows
    print(f"wrote {args.out}: {rows:,} rows, {len(writer.schema.names)} columns")


if __name__ == "__main__":
    main()
