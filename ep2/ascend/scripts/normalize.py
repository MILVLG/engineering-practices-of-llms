from pathlib import Path
import pyarrow.parquet as pq, pyarrow as pa
from concurrent.futures import ProcessPoolExecutor


def convert(p):
    out = Path("alpaca") / p.name
    schema = pa.schema(
        [("instruction", pa.string()), ("output", pa.string()), ("system", pa.string())]
    )
    with pq.ParquetWriter(out, schema) as w:
        for b in pq.ParquetFile(p).iter_batches(columns=["messages"], batch_size=1024):
            rows = []
            for ms in b.column(0).to_pylist():
                roles = [m["role"] for m in ms]
                assert roles in (
                    ["user", "assistant"],
                    ["system", "user", "assistant"],
                ), roles
                rows.append(
                    {
                        "instruction": ms[-2]["content"],
                        "output": ms[-1]["content"],
                        "system": ms[0]["content"] if len(ms) == 3 else "",
                    }
                )
            w.write_table(pa.Table.from_pylist(rows, schema=schema))
    return p.name


if __name__ == "__main__":
    Path("alpaca").mkdir(exist_ok=True)
    with ProcessPoolExecutor(10) as e:
        print(list(e.map(convert, sorted(Path("data/data").glob("*.parquet")))))
