"""
Stage 8 helper - export the small extra files the API needs for live demos (~1-2 min).

Run on Kaggle after 05_explain.py:
  python scripts/06_export_demo.py --features outputs --out outputs

Writes:
  demo_features.parquet  every clue for every HOLD payment, plus a sample of VERIFY
                         and ALLOW ones. With it the API can re-score a payment live
                         when the app changes something ("customer is now on a call").
  banks.json             bank_id -> bank name, for the dashboard
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clearflag import config, db  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="outputs")
    p.add_argument("--out", default="outputs")
    p.add_argument("--data", default=None, help="dataset folder (found automatically)")
    p.add_argument("--per-action", type=int, default=3000,
                   help="how many VERIFY and ALLOW payments to keep (all HOLD are kept)")
    args = p.parse_args()

    import duckdb

    explained = os.path.join(args.out, "explained_payments.parquet")
    eval_path = os.path.join(args.features, "features_eval.parquet")
    meta = json.load(open(os.path.join(args.out, "model_meta.json")))
    cols = sorted(set(meta["features"]) | {"txn_id", "amount", "cp_type", "bank_id",
                                           "preferred_language"})
    con = duckdb.connect()
    have = {r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{eval_path}')").fetchall()}
    sel = ", ".join(f'f."{c}"' for c in cols if c in have)
    n = int(args.per_action)
    out_path = os.path.join(args.out, "demo_features.parquet")
    con.execute(f"""
        COPY (
          WITH ex AS (SELECT CAST(txn_id AS VARCHAR) AS txn_id, action
                      FROM read_parquet('{explained}')),
          -- filter first, then sample (DuckDB samples the scan before a WHERE)
          v AS (SELECT * FROM ex WHERE action = 'verify'),
          a AS (SELECT * FROM ex WHERE action = 'allow'),
          pick AS (
            SELECT txn_id FROM ex WHERE action = 'hold'
            UNION ALL
            (SELECT txn_id FROM v USING SAMPLE {n} ROWS (reservoir, 42))
            UNION ALL
            (SELECT txn_id FROM a USING SAMPLE {n} ROWS (reservoir, 42))
          )
          SELECT {sel} FROM read_parquet('{eval_path}') f
          WHERE CAST(f.txn_id AS VARCHAR) IN (SELECT txn_id FROM pick)
        ) TO '{out_path}' (FORMAT parquet)
    """)
    rows = con.execute(f"SELECT count(*) FROM read_parquet('{out_path}')").fetchone()[0]
    mb = os.path.getsize(out_path) / 1e6
    print(f"wrote {out_path} ({rows:,} payments, {mb:.1f} MB)")

    try:
        base = db.find_data_dir(args.data)
        with open(os.path.join(base, config.BANKS_CSV)) as f:
            banks = {r["bank_id"]: r["bank_name"] for r in csv.DictReader(f)}
        with open(os.path.join(args.out, "banks.json"), "w") as f:
            json.dump(banks, f, indent=1)
        print(f"wrote banks.json ({len(banks)} banks)")
    except SystemExit:
        print("dataset not found, skipped banks.json (the dashboard will show bank ids)")


if __name__ == "__main__":
    main()
