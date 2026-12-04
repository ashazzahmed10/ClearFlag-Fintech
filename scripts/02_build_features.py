"""
Step 2 - Build the ClearFlag feature table and a lift report.

For every transfer debit (UPI, IMPS, NEFT, RTGS, OTHER) it builds past-only
features in four groups:
    1. Is this normal for you?    amount vs usual, bursts, balance, time
    2. Who is receiving it?       first-time payee, payee age, new payers, negative list
    3. Is your phone OK?          recent device binding, mobile number change
    4. Is someone coaching you?   call, screen share, new payee, OTP login (app sessions)

Outputs (in --out):
    features_train.parquet   all training-period frauds + a sample of normal payments
                             (column sample_weight restores true rates)
    features_eval.parquet    every candidate payment Oct 2025 - Mar 2026 (leaderboard)
    build_features_log.txt   timings, diagnostics and the lift report

Usage:
    python scripts/02_build_features.py [--data /path/to/d5] [--out outputs]
           [--neg-rate 0.05] [--account-sample 1.0] [--no-eval]
           [--work-dir /tmp/clearflag_work] [--memory-limit 24GB] [--threads 4]

Tip: try --account-sample 0.1 first (10% of accounts, a few minutes) to check
that everything runs, then run the full sample.
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clearflag import config, features, report  # noqa: E402
from clearflag.db import Tee, connect, find_data_dir, register_tables  # noqa: E402


def free_gb(path):
    os.makedirs(path, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def main():
    p = argparse.ArgumentParser(description="Build ClearFlag features")
    p.add_argument("--data", help="dataset root (auto-detected on Kaggle)")
    p.add_argument("--out", default="outputs", help="output folder")
    p.add_argument("--neg-rate", type=float, default=config.DEFAULT_NEG_RATE,
                   help="share of normal training payments to keep (default 0.05)")
    p.add_argument("--account-sample", type=float, default=1.0,
                   help="share of accounts to use, for quick test runs (default 1.0)")
    p.add_argument("--no-eval", action="store_true", help="skip the eval-period output")
    p.add_argument("--work-dir", default=None,
                   help="folder for the temporary DuckDB file and spill files "
                        "(default: /tmp/clearflag_work on Kaggle, else the output folder)")
    p.add_argument("--memory-limit", default=None, help="e.g. 24GB")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--keep-db", action="store_true", help="keep the temporary DuckDB file")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sys.stdout = Tee(os.path.join(args.out, "build_features_log.txt"))
    t0 = time.time()

    # Kaggle's /kaggle/working is capped at ~20 GB; /tmp usually has much more room.
    work = args.work_dir or ("/tmp/clearflag_work" if os.path.isdir("/kaggle") else args.out)

    base = find_data_dir(args.data)
    print(f"Data folder: {base}")
    print(f"Settings: neg_rate={args.neg_rate}, account_sample={args.account_sample}, "
          f"eval={'no' if args.no_eval else 'yes'}")
    print(f"Work folder: {work} ({free_gb(work):.0f} GB free); "
          f"output folder: {args.out} ({free_gb(args.out):.0f} GB free)")

    db_path = os.path.join(work, "work.duckdb")
    for f in (db_path, db_path + ".wal"):
        if os.path.exists(f):
            os.remove(f)
    con = connect(db_path, temp_dir=os.path.join(work, "duckdb_tmp"),
                  memory_limit=args.memory_limit, threads=args.threads)

    print("\nTables:")
    available = register_tables(con, base)
    print(f"  found: {', '.join(sorted(available))}")
    if "txn" not in available:
        sys.exit("Transactions not found.")

    print("\nBuilding:")
    features.build_history(con, args.account_sample)
    features.build_rolling_features(con)
    features.build_candidates(con, available)
    features.build_static(con, available)
    features.build_device_tables(con, available)
    mask_len = features.build_payee_links(con, available)
    features.drop(con, "hist", "cand")  # everything needed is now in cand_l
    features.build_payee_registry(con, available, mask_len)

    print("\nWriting:")
    train_path = features.write_outputs(con, args.out, args.neg_rate, not args.no_eval)

    print("\nDiagnostics:")
    features.diagnostics(con, args.out, not args.no_eval)

    print("\n" + "=" * 78 + "\nLIFT REPORT (training period)\n" + "=" * 78)
    report.lift_report(con, train_path)

    con.close()
    if not args.keep_db:
        shutil.rmtree(os.path.join(work, "duckdb_tmp"), ignore_errors=True)
        for f in (db_path, db_path + ".wal"):
            if os.path.exists(f):
                os.remove(f)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
