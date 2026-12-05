"""
Step 8 (optional) - S5 scam-call and SMS clues.

Two ways to run it:

  --inspect   (a few minutes, needs only the datasets)
      Finds the S5 data, prints its tables and columns, checks that it joins to D5
      customers, checks for leaks, and measures how much more often fraud happens
      after a risky call / unknown caller / SMS link. Run this first.

  (default)   (needs features_train.parquet + features_eval.parquet from step 2)
      Adds the s5_* clues to both feature files in place, then prints the same lift
      table on the training file. After this, rerun 04, 05, 06 (and 07): they pick
      up the new clues automatically, and 04 prints the AP with and without them.

Usage:
  python scripts/08_s5_features.py --inspect [--data D5] [--s5 S5_FOLDER]
  python scripts/08_s5_features.py --features outputs [--data D5] [--s5 S5_FOLDER]

Leak rules: only calls/SMS strictly before the payment; links between S5 and a
transaction id are never used (they would tell the model the answer).
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clearflag import config, s5  # noqa: E402
from clearflag.db import (Tee, connect, find_data_dir, print_table, query,  # noqa: E402
                          register_tables)


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def account_map_sql(available):
    parts = [f"SELECT account_id, customer_id FROM {t}" for t in ("accounts", "accounts_after")
             if t in available]
    if not parts:
        return None
    # one customer per account, so no payment is ever duplicated by the join
    return (f"SELECT account_id, min(customer_id) AS customer_id "
            f"FROM ({' UNION '.join(parts)}) GROUP BY account_id")


def pick_key(found, available):
    """Join S5 to payments by customer (via the accounts table) or by account."""
    roles = [f["roles"] for k, f in found.items() if k in ("calls", "messages")]
    if any("customer" in r for r in roles) and account_map_sql(available):
        return "customer"
    if any("account" in r for r in roles):
        return "account"
    return None


def pay_sql_for(source, key, available):
    """Payments with the S5 join key, from a table/parquet with account_id, ts."""
    if key == "account":
        return (f"SELECT txn_id, CAST(account_id AS VARCHAR) AS cust, ts, ts_precision "
                f"FROM {source}")
    return (f"SELECT p.txn_id, CAST(m.customer_id AS VARCHAR) AS cust, p.ts, p.ts_precision "
            f"FROM {source} p LEFT JOIN ({account_map_sql(available)}) m "
            f"ON m.account_id = p.account_id")


def inspect(con, s5_dir, found, available, key):
    section("1. S5 TABLES AND COLUMNS")
    for kind, f in found.items():
        print(f"\n[{kind}] {f['table']}")
        print(f"  columns: {', '.join(f['columns'])}")
        print(f"  matched: {f['roles']}")
        n = con.execute(f"SELECT count(*) FROM s5_{kind}").fetchall()[0][0]
        print(f"  rows: {n:,}")
        cols, rows = query(con, f"SELECT * FROM s5_{kind} LIMIT 5")
        print_table(cols, rows, max_width=22)
        tier = f["roles"].get("tier")
        if tier:
            print(f"\n  values of {tier}:")
            print_table(*query(con, f'SELECT "{tier}", count(*) n FROM s5_{kind} '
                                    "GROUP BY 1 ORDER BY 2 DESC LIMIT 12"))
        for role in ("known", "clicked", "link"):
            c = f["roles"].get(role)
            if c:
                print(f"\n  values of {c}:")
                print_table(*query(con, f'SELECT CAST("{c}" AS VARCHAR) v, count(*) n '
                                        f"FROM s5_{kind} GROUP BY 1 ORDER BY 2 DESC LIMIT 8"))

    section("2. TIME COVERAGE (events per month; leaderboard months are 2025-10 to 2026-03)")
    for kind in ("calls", "messages"):
        f = found.get(kind)
        if f and "ts" in f["roles"]:
            print(f"\n[{kind}]")
            print_table(*query(con, f"""
                SELECT strftime(CAST("{f['roles']['ts']}" AS TIMESTAMP), '%Y-%m') AS month,
                       count(*) AS events
                FROM s5_{kind} GROUP BY 1 ORDER BY 1"""), max_rows=40)

    section(f"3. DOES S5 JOIN TO D5? (by {key})")
    d5_keys = (f"SELECT DISTINCT CAST(customer_id AS VARCHAR) k FROM ({account_map_sql(available)})"
               if key == "customer" else
               "SELECT DISTINCT CAST(account_id AS VARCHAR) k FROM txn")
    con.execute(f"CREATE OR REPLACE TABLE d5_keys AS {d5_keys}")
    for kind in ("calls", "messages"):
        f = found.get(kind)
        if f and key in f["roles"]:
            c = f["roles"][key]
            r = con.execute(f"""
                SELECT count(DISTINCT e."{c}"),
                       count(DISTINCT CASE WHEN d.k IS NOT NULL THEN e."{c}" END)
                FROM s5_{kind} e LEFT JOIN d5_keys d ON d.k = CAST(e."{c}" AS VARCHAR)
            """).fetchall()[0]
            share = r[1] / r[0] if r[0] else 0
            print(f"  [{kind}] {r[0]:,} {key}s in S5, {r[1]:,} of them in D5 ({share:.1%})")
    print("  (D5 holds 15% of customers: ~15% means S5 covers everyone; ~100% means S5 was\n"
          "   cut to the D5 customers; 0% means the ids do not match - send this output.)")

    section("4. LEAK CHECK")
    if "fraud" in available:
        for kind in ("calls", "messages"):
            f = found.get(kind)
            if f and "txn" in f["roles"]:
                c = f["roles"]["txn"]
                r = con.execute(f"""
                    SELECT count(*), count(e."{c}"),
                           count(CASE WHEN fr.txn_id IS NOT NULL THEN 1 END)
                    FROM s5_{kind} e LEFT JOIN fraud fr
                      ON CAST(fr.txn_id AS VARCHAR) = CAST(e."{c}" AS VARCHAR)
                """).fetchall()[0]
                print(f"  [{kind}] {r[0]:,} events, {r[1]:,} linked to a txn, "
                      f"{r[2]:,} of those are reported frauds. The txn link is NOT used.")
    print("  If almost every customer with S5 events is a fraud victim, S5 only records scams\n"
          "  and the clues below would be too good to be true: see the lift table.")

    section("5. HOW STRONG ARE THE CLUES? (training-period transfer debits)")
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE s5_sample AS
        SELECT t.txn_id, t.account_id, CAST(t.txn_ts AS TIMESTAMP) AS ts, t.ts_precision,
               CASE WHEN f.txn_id IS NULL THEN 0 ELSE 1 END AS is_fraud,
               CASE WHEN f.txn_id IS NULL THEN 50.0 ELSE 1.0 END AS sample_weight
        FROM txn t LEFT JOIN (SELECT DISTINCT txn_id FROM fraud) f USING (txn_id)
        WHERE t.dc = 'D' AND t.status_std = 'SUCCESS'
          AND t.channel_std IN ({', '.join(f"'{c}'" for c in config.TRANSFER_CHANNELS)})
          AND CAST(t.txn_ts AS TIMESTAMP) BETWEEN TIMESTAMP '{config.TRAIN_START}'
                                              AND TIMESTAMP '{config.TRAIN_END}'
          AND (f.txn_id IS NOT NULL OR hash(t.txn_id) % 50 = 0)
    """)
    s5.compute_features(con, pay_sql_for("s5_sample", key, available))
    con.execute("CREATE OR REPLACE TABLE s5_lift AS "
                "SELECT * FROM s5_sample JOIN s5_feat USING (txn_id)")
    n = con.execute("SELECT count(*), sum(is_fraud) FROM s5_lift").fetchall()[0]
    print(f"  {n[0]:,} payments (all frauds + 1 in 50 others), {n[1]:,} frauds "
          f"({time.time() - t0:.0f}s)\n  lift = how many times more likely fraud is than "
          "for an average transfer\n")
    s5.lift_table(con, "s5_lift")
    print("\n  Note: 'risky-number' rows here use the FRI tier even if S5 gives no date for\n"
          "  when a number was flagged, so they may be too good (hindsight). Without a date,\n"
          "  the feature build leaves risky clues off unless you pass --snapshot-tier.")


def add_to_feature_files(con, features_dir, key, available):
    for name in ("features_train.parquet", "features_eval.parquet"):
        path = os.path.join(features_dir, name)
        if not os.path.exists(path):
            print(f"  {name} not found, skipped")
            continue
        t0 = time.time()
        src = f"read_parquet('{path}')"
        have = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
        old = [c for c in have if c.startswith("s5_")]   # rerun: replace old clues
        s5.compute_features(con, pay_sql_for(src, key, available))
        excl = f" EXCLUDE ({', '.join(old)})" if old else ""
        tmp = f"{path}.{os.getpid()}.tmp"
        con.execute(f"""
            COPY (SELECT f.*{excl}, {', '.join('s.' + c for c in s5.S5_COLUMNS)}
                  FROM {src} f LEFT JOIN s5_feat s USING (txn_id))
            TO '{tmp}' (FORMAT PARQUET)
        """)
        os.replace(tmp, path)
        n = con.execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchall()[0][0]
        print(f"  {name}: {n:,} rows, {len(s5.S5_COLUMNS)} S5 clues added "
              f"({time.time() - t0:.0f}s)")
    train = os.path.join(features_dir, "features_train.parquet")
    if os.path.exists(train):
        print("\nLift on the training file:")
        con.execute(f"CREATE OR REPLACE VIEW tr AS SELECT * FROM read_parquet('{train}')")
        s5.lift_table(con, "tr")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="D5 folder (auto-detected)")
    p.add_argument("--s5", help="S5 folder (auto-detected: a folder named like s5 or scam)")
    p.add_argument("--features", default="outputs", help="folder with features_*.parquet")
    p.add_argument("--out", default="outputs", help="where the log goes")
    p.add_argument("--inspect", action="store_true", help="look at S5 only, change nothing")
    p.add_argument("--snapshot-tier", action="store_true",
                   help="use the FRI tier even without a 'flagged since' date (may include "
                        "hindsight; only to compare)")
    p.add_argument("--work-dir", default=None)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = "s5_inspect_log.txt" if args.inspect else "s5_features_log.txt"
    sys.stdout = Tee(os.path.join(args.out, log))
    t0 = time.time()

    base = find_data_dir(args.data)
    s5_dir = s5.find_s5_dir(args.s5, base)
    print(f"D5 folder: {base}\nS5 folder: {s5_dir}")
    if not s5_dir:
        print("\nS5 not found. On Kaggle: Add Input -> search the organisers' S5 / scam\n"
              "dataset, then rerun (or pass --s5 /kaggle/input/<name>). Folders in input:")
        for d in sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else []:
            print(f"  /kaggle/input/{d}")
        sys.exit(1)

    work = args.work_dir or ("/tmp/clearflag_s5" if os.path.isdir("/kaggle") else args.out)
    os.makedirs(work, exist_ok=True)
    # one file per run, so two runs never delete each other's work
    db_path = os.path.join(work, f"s5_{os.getpid()}.duckdb")
    tmp_dir = os.path.join(work, f"duckdb_tmp_{os.getpid()}")
    con = connect(db_path, temp_dir=tmp_dir)

    print("\nD5 tables:")
    available = register_tables(con, base, names={"txn", "fraud", "accounts", "accounts_after"})
    print("\nS5 tables:")
    found = s5.register(con, s5_dir)
    key = pick_key(found, available)
    print(f"\nJoin key: {key}")
    # --inspect shows the snapshot tier as an upper bound; the model only gets it on request
    snap = args.snapshot_tier or args.inspect
    if args.snapshot_tier and not args.inspect:
        print("\nWARNING: --snapshot-tier uses FRI tiers that may have been set AFTER the\n"
              "payment. Use it only to compare, never for the demo or leaderboard model.\n")
    if key is None or not s5.build_events(con, found, key, snapshot_tier=snap):
        print("Could not find a customer/account id and a time column in the S5 calls or\n"
              "messages. Send this log so the column names in src/clearflag/s5.py can be fixed.")
        sys.exit(1)
    print("Events by kind:")
    print_table(*query(con, "SELECT kind, count(*) n, min(ts) first, max(ts) last "
                            "FROM s5_ev GROUP BY 1 ORDER BY 1"))

    if args.inspect:
        inspect(con, s5_dir, found, available, key)
    else:
        section("ADDING S5 CLUES TO THE FEATURE FILES")
        add_to_feature_files(con, args.features, key, available)
        print("\nNext: rerun 04_train_model.py, 05_explain.py, 06_export_demo.py "
              "(and 07_write_submission.py).")
    con.close()
    os.remove(db_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
