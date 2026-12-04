"""
Step 1 - Explore the dataset before any modelling.

Prints row counts and columns, banks, channels, data quality per bank,
reported fraud (banks, channels, months, amounts, hours, payments per scam),
report lag, which banks have app sessions, a quick signal check on session
flags, the leaderboard scope and complaint categories.

Usage:
    python scripts/01_explore_d5.py [--data /path/to/d5] [--out outputs/explore_output.txt]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clearflag import config  # noqa: E402
from clearflag.db import (  # noqa: E402
    Tee,
    connect,
    find_data_dir,
    print_table,
    query,
    register_tables,
)

TRAIN_END = config.TRAIN_END
EVAL_START = config.EVAL_START
EVAL_END = config.EVAL_END


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def run(con, title, sql, max_rows=60):
    """Run one query and print it; a failing query never stops the script."""
    print(f"\n--- {title}")
    t0 = time.time()
    try:
        cols, rows = query(con, sql)
        print_table(cols, rows, max_rows=max_rows)
        print(f"({min(len(rows), max_rows)} rows shown, {time.time() - t0:.1f}s)")
    except Exception as e:  # noqa: BLE001
        print(f"!! failed: {e}")


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--data", help="dataset root folder (auto-detected on Kaggle)")
    parser.add_argument("--out", default="outputs/explore_output.txt", help="log file")
    args = parser.parse_args()

    sys.stdout = Tee(args.out)
    base = find_data_dir(args.data)
    print(f"Data folder: {base}")

    con = connect()

    section("1. TABLES: row counts and columns")
    available = register_tables(con, base)
    for name in sorted(available - {"banks"}):
        n = query(con, f"SELECT count(*) FROM {name}")[1][0][0]
        cols = query(con, f"DESCRIBE {name}")[1]
        print(f"\n[{name}] {n:,} rows")
        print("   " + ", ".join(f"{c[0]}:{c[1]}" for c in cols))

    if "txn" not in available:
        sys.exit("Transactions not found, stopping.")

    # Normalised transaction view used by everything below
    con.execute(
        """
        CREATE VIEW t AS
        SELECT txn_id, bank_id, account_id,
               TRY_CAST(txn_ts AS TIMESTAMP) AS ts,
               ts_precision, TRY_CAST(amount AS DOUBLE) AS amount,
               dc, channel_std, status_std, cp_identifier, cp_type, mcc,
               balance_after, is_system_entry
        FROM txn
        """
    )
    bank_name = (
        "COALESCE(b.bank_name, t.bank_id)" if "banks" in available else "t.bank_id"
    )
    bank_join = "LEFT JOIN banks b ON b.bank_id = t.bank_id" if "banks" in available else ""

    section("2. BANKS")
    if "banks" in available:
        run(con, "banks.csv", "SELECT * FROM banks")

    section("3. TRANSACTIONS: values, channels, debits")
    run(con, "dc values", "SELECT dc, count(*) n FROM t GROUP BY 1 ORDER BY 2 DESC")
    run(con, "status_std values", "SELECT status_std, count(*) n FROM t GROUP BY 1 ORDER BY 2 DESC")
    run(con, "cp_type values", "SELECT cp_type, count(*) n FROM t GROUP BY 1 ORDER BY 2 DESC")
    run(
        con,
        "is_system_entry values",
        "SELECT is_system_entry, count(*) n FROM t GROUP BY 1 ORDER BY 2 DESC",
    )
    run(
        con,
        "Successful debits by channel (share of all successful debits)",
        """
        SELECT channel_std, count(*) n,
               round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct,
               round(median(amount)) AS median_amt
        FROM t WHERE dc = 'D' AND status_std = 'SUCCESS'
        GROUP BY 1 ORDER BY 2 DESC
        """,
    )
    run(
        con,
        "Successful debits by bank x channel",
        f"""
        SELECT {bank_name} AS bank, channel_std, count(*) n
        FROM t {bank_join}
        WHERE dc = 'D' AND status_std = 'SUCCESS'
        GROUP BY 1, 2 ORDER BY 1, 3 DESC
        """,
        max_rows=80,
    )

    section("4. DATA QUALITY PER BANK: time precision, balance, counterparty")
    run(
        con,
        "ts_precision by bank",
        f"""
        SELECT {bank_name} AS bank, ts_precision, count(*) n
        FROM t {bank_join} GROUP BY 1, 2 ORDER BY 1, 3 DESC
        """,
    )
    run(
        con,
        "Missing values by bank (% of rows)",
        f"""
        SELECT {bank_name} AS bank, count(*) n,
               round(100.0 * avg(CASE WHEN t.balance_after IS NULL THEN 1 ELSE 0 END), 1) AS pct_no_balance,
               round(100.0 * avg(CASE WHEN t.cp_identifier IS NULL THEN 1 ELSE 0 END), 1) AS pct_no_cp,
               round(100.0 * avg(CASE WHEN t.mcc IS NULL THEN 1 ELSE 0 END), 1) AS pct_no_mcc,
               round(100.0 * avg(CASE WHEN t.ts IS NULL THEN 1 ELSE 0 END), 1) AS pct_bad_ts
        FROM t {bank_join} GROUP BY 1 ORDER BY 1
        """,
    )
    run(con, "Date range", "SELECT min(ts) first_txn, max(ts) last_txn FROM t")
    run(
        con,
        "Duplicate txn_id check",
        "SELECT count(*) AS n_rows, count(DISTINCT txn_id) AS n_distinct_ids FROM t",
    )

    if "fraud" in available:
        section("5. REPORTED FRAUD (training labels)")
        con.execute(
            """
            CREATE VIEW f AS
            SELECT t.*, TRY_CAST(fr.report_date AS DATE) AS report_date
            FROM fraud fr JOIN t USING (txn_id)
            """
        )
        run(
            con,
            "Labels matched to transactions",
            """
            SELECT (SELECT count(*) FROM fraud) AS labels,
                   (SELECT count(*) FROM f) AS matched_to_txn
            """,
        )
        run(
            con,
            "Fraud rate among successful debits in training period",
            f"""
            SELECT count(*) AS debits,
                   (SELECT count(*) FROM f WHERE dc = 'D') AS fraud_debits,
                   round(100.0 * (SELECT count(*) FROM f WHERE dc = 'D') / count(*), 4) AS pct_fraud
            FROM t WHERE dc = 'D' AND status_std = 'SUCCESS' AND ts <= TIMESTAMP '{TRAIN_END}'
            """,
        )
        run(
            con,
            "Fraud by bank",
            f"""
            SELECT {bank_name} AS bank, count(*) n,
                   round(median(t.amount)) median_amt, round(max(t.amount)) max_amt
            FROM f t {bank_join} GROUP BY 1 ORDER BY 2 DESC
            """,
        )
        run(
            con,
            "Fraud by channel",
            """
            SELECT channel_std, dc, status_std, count(*) n, round(median(amount)) median_amt
            FROM f GROUP BY 1, 2, 3 ORDER BY 4 DESC
            """,
        )
        run(
            con,
            "Fraud by month",
            "SELECT strftime(ts, '%Y-%m') AS month, count(*) n FROM f GROUP BY 1 ORDER BY 1",
        )
        run(
            con,
            "Fraud amount buckets",
            """
            SELECT CASE WHEN amount < 1000 THEN 'a <1k'
                        WHEN amount < 10000 THEN 'b 1k-10k'
                        WHEN amount < 50000 THEN 'c 10k-50k'
                        WHEN amount < 200000 THEN 'd 50k-2L'
                        ELSE 'e 2L+' END AS bucket, count(*) n
            FROM f GROUP BY 1 ORDER BY 1
            """,
        )
        run(
            con,
            "Fraud by hour of day (second/minute precision only)",
            """
            SELECT hour(ts) AS hr, count(*) n FROM f
            WHERE ts_precision IN ('second', 'minute') GROUP BY 1 ORDER BY 1
            """,
        )
        run(
            con,
            "Frauds per victim account (how many payments in one scam?)",
            """
            WITH per_acct AS (SELECT account_id, count(*) k FROM f GROUP BY 1)
            SELECT k AS frauds_on_account, count(*) accounts
            FROM per_acct GROUP BY 1 ORDER BY 1
            """,
            max_rows=25,
        )

        section("6. REPORT LAG (days from payment to report)")
        run(
            con,
            "Lag distribution",
            """
            WITH l AS (SELECT date_diff('day', CAST(ts AS DATE), report_date) d FROM f)
            SELECT min(d) min_d, quantile_cont(d, 0.25) p25, median(d) p50,
                   quantile_cont(d, 0.75) p75, quantile_cont(d, 0.9) p90, max(d) max_d
            FROM l
            """,
        )
        run(
            con,
            "Lag buckets",
            """
            WITH l AS (SELECT date_diff('day', CAST(ts AS DATE), report_date) d FROM f)
            SELECT CASE WHEN d <= 1 THEN 'a 0-1 d' WHEN d <= 7 THEN 'b 2-7 d'
                        WHEN d <= 30 THEN 'c 8-30 d' WHEN d <= 90 THEN 'd 31-90 d'
                        ELSE 'e 90+ d' END AS lag, count(*) n
            FROM l GROUP BY 1 ORDER BY 1
            """,
        )

    if "sessions" in available:
        section("7. APP SESSIONS: which banks have them")
        con.execute(
            "CREATE VIEW s AS SELECT *, TRY_CAST(start_ts AS TIMESTAMP) AS sts FROM sessions"
        )
        s_bank = (
            "COALESCE(b.bank_name, s.bank_id)" if "banks" in available else "s.bank_id"
        )
        s_join = "LEFT JOIN banks b ON b.bank_id = s.bank_id" if "banks" in available else ""
        run(
            con,
            "Sessions by bank",
            f"SELECT {s_bank} AS bank, count(*) n FROM s {s_join} GROUP BY 1 ORDER BY 2 DESC",
        )
        if "session_txn" in available:
            run(
                con,
                "Share of successful debits linked to a session, by bank",
                f"""
                SELECT {bank_name} AS bank, count(*) debits,
                       count(st.txn_id) linked,
                       round(100.0 * count(st.txn_id) / count(*), 1) pct_linked
                FROM t {bank_join}
                LEFT JOIN (SELECT DISTINCT txn_id FROM session_txn) st USING (txn_id)
                WHERE t.dc = 'D' AND t.status_std = 'SUCCESS'
                GROUP BY 1 ORDER BY 1
                """,
            )
            if "fraud" in available:
                run(
                    con,
                    "Share of reported frauds that have a session",
                    """
                    SELECT count(*) frauds,
                           count(st.txn_id) with_session,
                           round(100.0 * count(st.txn_id) / count(*), 1) pct
                    FROM f LEFT JOIN (SELECT DISTINCT txn_id FROM session_txn) st USING (txn_id)
                    """,
                )

                section("8. QUICK SIGNAL CHECK: fraud vs normal sessions (training period)")
                con.execute(
                    f"""
                    CREATE VIEW sl AS
                    SELECT s.session_id,
                           max(CASE WHEN fr.txn_id IS NOT NULL THEN 1 ELSE 0 END) AS is_fraud,
                           any_value(s.active_call_flag) AS active_call_flag,
                           any_value(s.screen_share_flag) AS screen_share_flag,
                           any_value(s.new_payee_added) AS new_payee_added,
                           any_value(s.auth_method) AS auth_method,
                           any_value(hour(s.sts)) AS hr
                    FROM s JOIN session_txn st USING (session_id)
                    LEFT JOIN fraud fr ON fr.txn_id = st.txn_id
                    WHERE s.sts <= TIMESTAMP '{TRAIN_END}'
                    GROUP BY 1
                    """
                )
                for col in ["active_call_flag", "screen_share_flag", "new_payee_added"]:
                    run(
                        con,
                        f"{col}: % of sessions with it, fraud vs normal",
                        f"""
                        SELECT is_fraud, count(*) sessions,
                               round(100.0 * avg(CASE WHEN CAST({col} AS VARCHAR) IN
                                     ('1','true','True','Y','y','TRUE') THEN 1 ELSE 0 END), 2) AS pct_flag
                        FROM sl GROUP BY 1 ORDER BY 1
                        """,
                    )
                run(
                    con,
                    "auth_method: fraud vs normal",
                    """
                    SELECT auth_method, is_fraud, count(*) n FROM sl
                    GROUP BY 1, 2 ORDER BY 1, 2
                    """,
                )

    section("9. SCORING SCOPE (leaderboard)")
    run(
        con,
        "Successful debits Oct 2025 - Mar 2026 (expected 12,079,884)",
        f"""
        SELECT count(*) n FROM t
        WHERE dc = 'D' AND status_std = 'SUCCESS'
          AND ts BETWEEN TIMESTAMP '{EVAL_START}' AND TIMESTAMP '{EVAL_END}'
        """,
    )

    if "complaints" in available:
        section("10. COMPLAINTS (possible extra fraud labels)")
        run(
            con,
            "Complaint categories",
            "SELECT category, count(*) n FROM complaints GROUP BY 1 ORDER BY 2 DESC",
        )
        run(
            con,
            "Complaints with a stated RRN / amount / date",
            """
            SELECT count(*) n,
                   count(stated_rrn) with_rrn,
                   count(stated_amount) with_amount,
                   count(stated_txn_date) with_date
            FROM complaints
            """,
        )

    print("\nDone. Output saved to", args.out)


if __name__ == "__main__":
    main()
