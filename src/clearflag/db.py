"""Finding the data and opening it in DuckDB."""

import glob
import os
import sys

import duckdb

from . import config


def find_data_dir(cli_path=None):
    """Return the dataset root: the path given, else search Kaggle input and cwd."""
    if cli_path:
        if not os.path.isdir(cli_path):
            sys.exit(f"Data folder not found: {cli_path}")
        return cli_path
    for root in ["/kaggle/input", "."]:
        hits = glob.glob(os.path.join(root, "**", config.BANKS_CSV), recursive=True)
        if hits:
            return os.path.dirname(os.path.dirname(hits[0]))
    sys.exit("Could not find the dataset. Pass its folder with --data /path/to/d5")


def table_glob(base, rel):
    """Glob for a table stored as one parquet file or a folder of parquet files."""
    path = os.path.join(base, rel)
    if "*" in os.path.basename(path):
        return path
    if path.endswith(".parquet") and os.path.isfile(path):
        return path
    return os.path.join(path, "**", "*.parquet")


def has_files(pattern):
    return len(glob.glob(pattern, recursive=True)) > 0


def connect(db_path=":memory:", temp_dir=None, memory_limit=None, threads=None):
    """Open DuckDB with settings that let big jobs spill to disk instead of crashing."""
    con = duckdb.connect(db_path)
    con.execute("SET preserve_insertion_order = false")
    if temp_dir:
        os.makedirs(temp_dir, exist_ok=True)
        con.execute(f"SET temp_directory = '{temp_dir}'")
    if memory_limit:
        con.execute(f"SET memory_limit = '{memory_limit}'")
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    return con


def register_tables(con, base, names=None, verbose=True):
    """Create one view per table. Returns the set of names that exist."""
    available = set()
    for name, rel in config.TABLES.items():
        if names and name not in names:
            continue
        pattern = table_glob(base, rel)
        if not has_files(pattern):
            if verbose:
                print(f"  [{name}] not found ({pattern})")
            continue
        con.execute(
            f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{pattern}', "
            f"union_by_name = true, hive_partitioning = false)"
        )
        available.add(name)
    banks = os.path.join(base, config.BANKS_CSV)
    if os.path.isfile(banks):
        con.execute(f"CREATE OR REPLACE VIEW banks AS SELECT * FROM read_csv_auto('{banks}')")
        available.add("banks")
    return available


def query(con, sql):
    """Run SQL and return (column_names, rows). Works on DuckDB 1.x and 2.x."""
    cur = con.execute(sql)
    return [d[0] for d in cur.description], cur.fetchall()


def print_table(cols, rows, max_rows=60, max_width=40):
    """Print query results as a plain aligned table."""
    rows = rows[:max_rows]
    str_rows = [["" if v is None else str(v) for v in r] for r in rows]
    widths = [len(c) for c in cols]
    for r in str_rows:
        widths = [max(w, min(len(v), max_width)) for w, v in zip(widths, r)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for r in str_rows:
        print("  ".join(v[:max_width].ljust(w) for v, w in zip(r, widths)))


class Tee:
    """Send printed output to the screen and a log file at the same time."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()
