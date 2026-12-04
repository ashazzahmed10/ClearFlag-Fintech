"""
Step 2b - Find out how payees in transactions link to the D3 payee tables.

The first feature run matched only 4.5% of payments to the payee registry, and
no payment matched the negative registry. This script prints real examples of
each identifier and tries several ways of matching them, so we can fix the join.

It also checks how often merchants, cash and bank counterparties appear in fraud.

Usage:
    python scripts/03_inspect_ids.py [--data /path/to/d5] [--out outputs/inspect_ids.txt]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clearflag import config  # noqa: E402
from clearflag.db import Tee, connect, find_data_dir, print_table, query, register_tables  # noqa: E402

TRANSFER = ", ".join(f"'{c}'" for c in config.TRANSFER_CHANNELS)


def run(con, title, sql, max_rows=40):
    print(f"\n--- {title}")
    t0 = time.time()
    try:
        cols, rows = query(con, sql)
        print_table(cols, rows, max_rows=max_rows, max_width=60)
        print(f"({time.time() - t0:.1f}s)")
    except Exception as e:  # noqa: BLE001
        print(f"!! failed: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data")
    p.add_argument("--out", default="outputs/inspect_ids.txt")
    args = p.parse_args()
    sys.stdout = Tee(args.out)

    base = find_data_dir(args.data)
    print(f"Data folder: {base}")
    con = connect()
    avail = register_tables(con, base)
    print(f"Tables: {', '.join(sorted(avail))}")

    # A manageable slice of transfer debits: 2% of accounts.
    con.execute(f"""
        CREATE TABLE t AS
        SELECT txn_id, bank_id, account_id, CAST(txn_ts AS TIMESTAMP) ts, amount,
               channel_std, cp_identifier, cp_type
        FROM txn
        WHERE dc = 'D' AND status_std = 'SUCCESS' AND channel_std IN ({TRANSFER})
          AND hash(account_id) % 100 < 2
    """)
    print(f"Sample: {query(con, 'SELECT count(*) FROM t')[1][0][0]:,} transfer debits")

    print("\n" + "=" * 78 + "\n1. WHAT cp_identifier LOOKS LIKE\n" + "=" * 78)
    run(con, "Examples by bank and counterparty type", """
        SELECT bank_id, cp_type, channel_std, any_value(cp_identifier) ex1,
               min(cp_identifier) ex2, max(cp_identifier) ex3,
               count(*) n, count(DISTINCT cp_identifier) distinct_ids,
               round(avg(length(cp_identifier)), 1) avg_len,
               round(100 * avg(CASE WHEN cp_identifier LIKE '%@%' THEN 1 ELSE 0 END), 1) pct_with_at
        FROM t GROUP BY 1, 2, 3 ORDER BY 1, n DESC
    """, max_rows=80)
    run(con, "Does the same account pay the same cp_identifier more than once?", """
        SELECT round(avg(k), 2) avg_payments_per_account_payee, max(k) max_k,
               round(100 * avg(CASE WHEN k > 1 THEN 1 ELSE 0 END), 1) pct_pairs_repeated
        FROM (SELECT account_id, cp_identifier, count(*) k FROM t GROUP BY 1, 2)
    """)
    run(con, "Is one cp_identifier paid by several accounts?", """
        SELECT round(avg(n_acc), 2) avg_accounts_per_cp, max(n_acc) max_accounts,
               round(100 * avg(CASE WHEN n_acc > 1 THEN 1 ELSE 0 END), 1) pct_cp_shared
        FROM (SELECT bank_id, cp_identifier, count(DISTINCT account_id) n_acc FROM t GROUP BY 1, 2)
    """)

    if "fraud" in avail:
        print("\n" + "=" * 78 + "\n2. FRAUD BY COUNTERPARTY TYPE (all training frauds)\n" + "=" * 78)
        run(con, "Fraud payments by cp_type", """
            SELECT x.cp_type, x.channel_std, count(*) n, any_value(x.cp_identifier) example
            FROM fraud f JOIN txn x USING (txn_id) GROUP BY 1, 2 ORDER BY n DESC
        """)
        run(con, "All successful transfer debits by cp_type (for comparison)", f"""
            SELECT cp_type, count(*) n FROM txn
            WHERE dc = 'D' AND status_std = 'SUCCESS' AND channel_std IN ({TRANSFER})
            GROUP BY 1 ORDER BY n DESC
        """)

    if "payees" in avail:
        print("\n" + "=" * 78 + "\n3. PAYEE REGISTRY (D3)\n" + "=" * 78)
        run(con, "Examples by bank and payee_type", """
            SELECT bank_id, payee_type, any_value(payee_ref) ref_ex,
                   min(payee_identifier) id_ex1, max(payee_identifier) id_ex2, count(*) n,
                   round(avg(length(payee_identifier)), 1) avg_len,
                   round(100 * avg(CASE WHEN payee_identifier LIKE '%@%' THEN 1 ELSE 0 END), 1)
                       pct_with_at
            FROM payees GROUP BY 1, 2 ORDER BY 1, n DESC
        """, max_rows=60)
        run(con, "Matching tries (share of sample transfers that find a registry row)", """
            WITH p AS (SELECT DISTINCT bank_id, payee_identifier, payee_ref FROM payees)
            SELECT
              (SELECT round(100 * avg(CASE WHEN EXISTS (SELECT 1 FROM p WHERE
                   p.payee_identifier = t.cp_identifier) THEN 1 ELSE 0 END), 2) FROM t)
                  AS exact_any_bank,
              (SELECT round(100 * avg(CASE WHEN EXISTS (SELECT 1 FROM p WHERE
                   p.bank_id = t.bank_id AND p.payee_identifier = t.cp_identifier) THEN 1 ELSE 0 END), 2)
                   FROM t) AS exact_same_bank,
              (SELECT round(100 * avg(CASE WHEN EXISTS (SELECT 1 FROM p WHERE
                   lower(trim(p.payee_identifier)) = lower(trim(t.cp_identifier))) THEN 1 ELSE 0 END), 2)
                   FROM t) AS lower_trim,
              (SELECT round(100 * avg(CASE WHEN EXISTS (SELECT 1 FROM p WHERE
                   p.payee_ref = t.cp_identifier) THEN 1 ELSE 0 END), 2) FROM t) AS cp_equals_ref
        """)
        run(con, "Matched examples (if any)", """
            SELECT t.bank_id, t.cp_type, t.cp_identifier, p.payee_ref, p.payee_type
            FROM t JOIN payees p ON p.payee_identifier = t.cp_identifier LIMIT 10
        """)

    if "network" in avail:
        print("\n" + "=" * 78 + "\n4. NETWORK (account -> payee_ref per month)\n" + "=" * 78)
        run(con, "Columns and examples", "SELECT * FROM network LIMIT 8")
        run(con, "Does network count per account-month equal distinct cp_identifier?", """
            WITH tx AS (SELECT account_id,
                               date_diff('month', DATE '2024-04-01', CAST(ts AS DATE)) + 1 AS m,
                               count(DISTINCT cp_identifier) n_cp, count(*) n_txn
                        FROM t GROUP BY 1, 2),
                 nw AS (SELECT account_id, TRY_CAST(month AS INT) m,
                               count(DISTINCT payee_ref) n_ref, sum(n_txn) n_txn_nw
                        FROM network WHERE account_id IN (SELECT DISTINCT account_id FROM t)
                        GROUP BY 1, 2)
            SELECT tx.account_id, tx.m, tx.n_cp, nw.n_ref, tx.n_txn, nw.n_txn_nw
            FROM tx JOIN nw ON nw.account_id = tx.account_id AND nw.m = tx.m
            ORDER BY tx.account_id, tx.m LIMIT 25
        """)

    if "negative" in avail:
        print("\n" + "=" * 78 + "\n5. NEGATIVE REGISTRY\n" + "=" * 78)
        run(con, "Examples", "SELECT * FROM negative LIMIT 10")
        run(con, "Matching tries against all transfer debits", f"""
            SELECT
              (SELECT count(*) FROM txn x JOIN negative n ON n.vpa = x.cp_identifier
               WHERE x.dc = 'D' AND x.channel_std IN ({TRANSFER})) AS cp_equals_vpa,
              (SELECT count(*) FROM txn x JOIN negative n ON n.account_id = x.cp_identifier
               WHERE x.dc = 'D' AND x.channel_std IN ({TRANSFER})) AS cp_equals_account,
              (SELECT count(*) FROM txn x JOIN negative n ON n.account_id = x.account_id
               WHERE x.dc = 'C') AS credits_into_listed_accounts
        """)

    if "payee_daily" in avail:
        print("\n" + "=" * 78 + "\n6. PAYEE DAILY PAYERS\n" + "=" * 78)
        run(con, "Examples", "SELECT * FROM payee_daily LIMIT 8")

    print("\nDone. Output saved to", args.out)


if __name__ == "__main__":
    main()
