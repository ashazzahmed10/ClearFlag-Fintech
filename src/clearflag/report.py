"""
Lift report: for each feature, how much more (or less) often fraud happens at
each value compared with the overall fraud rate. Uses sample weights, so rates
are correct even though negatives were sampled.

lift = fraud rate in this bucket / overall fraud rate
       (2.0 = twice as likely as an average payment, 0.5 = half as likely)
"""

from .db import print_table, query

BINARY = [
    "first_time_payee",
    "is_night",
    "drains_balance",
    "has_session",
    "sess_active_call",
    "sess_screen_share",
    "sess_new_payee_added",
    "sess_otp_login",
    "sess_new_device",
    "payee_on_negative_list",
]

NUMERIC = [
    "amount",
    "amt_vs_avg_90d",
    "amt_vs_max_90d",
    "share_of_balance",
    "hours_since_prev_debit",
    "acct_n_prior",
    "acct_n_24h",
    "acct_n_1h",
    "n_prior_to_payee",
    "days_since_first_to_payee",
    "n_to_payee_24h",
    "sum_to_payee_24h",
    "acct_new_payees_24h",
    "acct_new_payees_7d",
    "acct_amt_to_young_payees_7d",
    "payee_n_prior",
    "payee_new_payers_7d",
    "payee_vpa_age_days",
    "payee_bank_age_days",
    "payee_daily_payers_7d",
    "payee_daily_payers_prev_day",
    "days_since_device_bind",
    "days_since_mobile_change",
    "account_age_days",
    "customer_age",
    "sess_secs_to_payment",
    "sess_n_prev_24h",
]

CATEGORICAL = [
    "bank_id",
    "channel_std",
    "cp_type",
    "sess_auth_method",
    "last_bind_reason",
    "payee_type",
    "payee_link_method",
    "product_family",
    "occupation",
    "rural_urban",
    "preferred_language",
    "customer_type",
]


def _columns(con, table):
    return {r[0] for r in query(con, f"DESCRIBE {table}")[1]}


def _binned_sql(con, f, n_bins, stats):
    """Bins from quantile cut points. Repeated cut points merge, so a column that is
    mostly 0 gets one '0' bin instead of several identical ones."""
    qs = ", ".join(str(i / n_bins) for i in range(1, n_bins))
    cuts = query(con, f"SELECT quantile_disc({f}, [{qs}]) FROM lr WHERE {f} IS NOT NULL")[1]
    cuts = sorted({c for c in (cuts[0][0] or []) if c is not None})
    case = " ".join(f"WHEN {f} <= {float(c)!r} THEN {i + 1}" for i, c in enumerate(cuts))
    bin_expr = f"CASE WHEN {f} IS NULL THEN NULL {case} ELSE {len(cuts) + 1} END"
    return f"""
        SELECT {bin_expr} AS bin, round(min({f}), 2) AS lo, round(max({f}), 2) AS hi, {stats}
        FROM lr GROUP BY 1 ORDER BY 1 NULLS LAST
    """


def lift_report(con, parquet_path, n_bins=5):
    con.execute(f"CREATE OR REPLACE VIEW lr AS SELECT * FROM read_parquet('{parquet_path}')")
    cols = _columns(con, "lr")
    base = query(
        con,
        "SELECT sum(is_fraud), sum(sample_weight), sum(is_fraud) / sum(sample_weight) FROM lr",
    )[1][0]
    frauds, weighted_n, rate = base
    print(f"\nOverall: {int(frauds):,} frauds in ~{weighted_n:,.0f} payments "
          f"(rate {100 * rate:.4f}%)")

    def show(title, sql):
        print(f"\n--- {title}")
        try:
            c, r = query(con, sql)
            print_table(c, r)
        except Exception as e:  # noqa: BLE001
            print(f"!! failed: {e}")

    stats = f"""
        round(sum(sample_weight)) AS payments,
        sum(is_fraud) AS frauds,
        round(100 * sum(is_fraud) / sum(sample_weight), 4) AS fraud_pct,
        round(sum(is_fraud) / sum(sample_weight) / {rate}, 2) AS lift
    """

    print("\n" + "=" * 78 + "\nBINARY FEATURES\n" + "=" * 78)
    for f in BINARY:
        if f in cols:
            show(f, f"SELECT {f} AS value, {stats} FROM lr GROUP BY 1 ORDER BY 1 NULLS LAST")

    print("\n" + "=" * 78 + f"\nNUMERIC FEATURES (up to {n_bins} bins of similar size; "
          "equal values share a bin; NULL shown apart)\n" + "=" * 78)
    for f in NUMERIC:
        if f in cols:
            show(f, _binned_sql(con, f, n_bins, stats))

    print("\n" + "=" * 78 + "\nCATEGORICAL FEATURES (top 12 by payments)\n" + "=" * 78)
    for f in CATEGORICAL:
        if f in cols:
            show(
                f,
                f"SELECT {f} AS value, {stats} FROM lr GROUP BY 1 "
                f"ORDER BY payments DESC LIMIT 12",
            )
