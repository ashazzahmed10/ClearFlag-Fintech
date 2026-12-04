"""
Feature building for ClearFlag. Every feature uses only what was known BEFORE
the payment (strictly earlier timestamps), so the same logic can run live.

Pipeline (each step creates one DuckDB table):
    hist        successful, non-system debits (all channels) = payment history
    f_acct      "is this normal for you?" rolling account features
    f_pay       per account x payee history (first-time payee, bursts)
    f_newpay    account-level count of new payees recently
    f_payee     payee-side activity across accounts of the same bank
    cand        transfer debits to score (UPI, IMPS, NEFT, RTGS, OTHER) + labels
    acct, cust  static account and customer attributes
    sess        app sessions with device history
    features    everything joined, one row per candidate payment

Notes on time precision: Meridian records dates only (ts = midnight), so
"strictly earlier" excludes the same day; hour and 1-hour features are NULL there.
"""

import time

from . import config

TRANSFER_SQL = ", ".join(f"'{c}'" for c in config.TRANSFER_CHANNELS)

# Strictly-past frames: same-timestamp rows never see each other.
PAST = "INTERVAL 1 MICROSECOND PRECEDING"


def _w(partition, span):
    """Window clause body over a strictly-past time range."""
    start = "UNBOUNDED PRECEDING" if span is None else f"INTERVAL {span} PRECEDING"
    return f"(PARTITION BY {partition} ORDER BY ts RANGE BETWEEN {start} AND {PAST})"


def _step(con, name, sql, log=True):
    t0 = time.time()
    con.execute(sql)
    if log:
        n = con.execute(f"SELECT count(*) FROM {name}").fetchall()[0][0]
        print(f"  {name:<10} {n:>14,} rows  ({time.time() - t0:,.1f}s)")


def build_history(con, account_sample=1.0):
    """Step 1: payment history = every successful customer debit."""
    sample = ""
    if account_sample < 1.0:
        sample = f"AND (hash(account_id) % 10000) < {int(account_sample * 10000)}"
    _step(
        con,
        "hist",
        f"""
        CREATE OR REPLACE TABLE hist AS
        SELECT txn_id, bank_id, account_id,
               CAST(txn_ts AS TIMESTAMP) AS ts, ts_precision,
               CAST(amount AS DOUBLE) AS amount, channel_std,
               NULLIF(trim(cp_identifier), '') AS cp_identifier, cp_type, mcc,
               CAST(balance_after AS DOUBLE) AS balance_after,
               channel_std IN ({TRANSFER_SQL}) AS is_transfer
        FROM txn
        WHERE dc = 'D' AND status_std = 'SUCCESS'
          AND NOT COALESCE(is_system_entry, false)
          AND txn_ts IS NOT NULL
          {sample}
        """,
    )


def build_rolling_features(con):
    """Steps 2-3: rolling history features, computed in two passes into ONE table
    (no big joins later, which is what ran out of disk on the full data).

    Pass 1 (roll1), per payment:
        is this normal for this account?   counts and amounts in the last 1h/24h/7d/90d
        this account's history with this payee   first-time payee, repeat payments
    Pass 2 (roll), using pass-1 columns, transfers only:
        how many brand-new payees this account started paying recently
        payee side: how busy is the payee, how many new payers are arriving
        (mule accounts suddenly receive from many first-time payers)
    """
    _step(
        con,
        "roll1",
        f"""
        CREATE OR REPLACE TABLE roll1 AS
        SELECT h.*,
               count(*)     OVER w_all AS acct_n_prior,
               max(ts)      OVER w_all AS acct_prev_ts,
               count(*)     OVER w90   AS acct_n_90d,
               avg(amount)  OVER w90   AS acct_avg_amt_90d,
               max(amount)  OVER w90   AS acct_max_amt_90d,
               count(*)     OVER w7    AS acct_n_7d,
               count(*)     OVER w24   AS acct_n_24h,
               COALESCE(sum(amount) OVER w24, 0) AS acct_sum_24h,
               count(*)     OVER w1    AS acct_n_1h,
               COALESCE(sum(amount) OVER w1, 0)  AS acct_sum_1h,
               count(*) OVER wp_all AS pay_n_prior,
               min(ts)  OVER wp_all AS pay_first_ts,
               count(*) OVER wp24   AS pay_n_24h,
               COALESCE(sum(amount) OVER wp24, 0) AS pay_sum_24h,
               COALESCE(sum(amount) OVER wp7, 0)  AS pay_sum_7d
        FROM hist h
        WINDOW w_all  AS {_w('account_id', None)},
               w90    AS {_w('account_id', '90 DAYS')},
               w7     AS {_w('account_id', '7 DAYS')},
               w24    AS {_w('account_id', '24 HOURS')},
               w1     AS {_w('account_id', '1 HOUR')},
               wp_all AS {_w('account_id, cp_identifier', None)},
               wp24   AS {_w('account_id, cp_identifier', '24 HOURS')},
               wp7    AS {_w('account_id, cp_identifier', '7 DAYS')}
        """,
    )
    NEW = "pay_n_prior = 0 AND is_transfer AND cp_identifier IS NOT NULL"  # noqa: N806
    FIRST = "pay_n_prior = 0 AND cp_identifier IS NOT NULL"  # noqa: N806
    _step(
        con,
        "roll",
        f"""
        CREATE OR REPLACE TABLE roll AS
        SELECT * FROM (
            SELECT r.*,
                   COALESCE(sum(CASE WHEN {NEW} THEN 1 ELSE 0 END) OVER w24, 0)
                       AS acct_new_payees_24h,
                   COALESCE(sum(CASE WHEN {NEW} THEN 1 ELSE 0 END) OVER w7, 0)
                       AS acct_new_payees_7d,
                   COALESCE(sum(CASE WHEN cp_identifier IS NOT NULL
                                      AND (ts - pay_first_ts <= INTERVAL 7 DAYS
                                           OR pay_n_prior = 0)
                                     THEN amount ELSE 0 END) OVER w7, 0)
                       AS acct_amt_to_young_payees_7d,
                   count(*) OVER wc_all AS payee_n_prior,
                   count(*) OVER wc7    AS payee_n_7d,
                   COALESCE(sum(CASE WHEN {FIRST} THEN 1 ELSE 0 END) OVER wc7, 0)
                       AS payee_new_payers_7d,
                   COALESCE(sum(CASE WHEN {FIRST} THEN 1 ELSE 0 END) OVER wc1, 0)
                       AS payee_new_payers_24h
            FROM roll1 r
            WINDOW w24    AS {_w('account_id', '24 HOURS')},
                   w7     AS {_w('account_id', '7 DAYS')},
                   wc_all AS {_w('bank_id, cp_identifier', None)},
                   wc7    AS {_w('bank_id, cp_identifier', '7 DAYS')},
                   wc1    AS {_w('bank_id, cp_identifier', '24 HOURS')}
        )
        WHERE is_transfer  -- history used everything; we only score transfers
        """,
    )
    drop(con, "roll1")


def drop(con, *names):
    """Delete tables we no longer need, so the work file stays small."""
    for n in names:
        con.execute(f"DROP TABLE IF EXISTS {n}")
    con.execute("CHECKPOINT")


def build_candidates(con, available):
    """Step 4: the payments we score (transfer debits) with their labels."""
    fraud = (
        "LEFT JOIN (SELECT txn_id, min(CAST(report_date AS TIMESTAMP)) AS report_date "
        "FROM fraud GROUP BY txn_id) fr USING (txn_id)"
        if "fraud" in available
        else ""
    )
    is_fraud = "CASE WHEN fr.txn_id IS NOT NULL THEN 1 ELSE 0 END" if fraud else "0"
    report_date = "fr.report_date" if fraud else "CAST(NULL AS TIMESTAMP)"
    _step(
        con,
        "cand",
        f"""
        CREATE OR REPLACE TABLE cand AS
        SELECT h.*,
               CASE WHEN h.ts <= TIMESTAMP '{config.TRAIN_END}' THEN 'train' ELSE 'eval' END
                   AS period,
               {is_fraud} AS is_fraud,
               {report_date} AS report_date
        FROM roll h {fraud}
        """,
    )
    drop(con, "roll")
    # Extra weak labels: complaints matched on account + amount + date.
    if "complaints" in available:
        _step(
            con,
            "cmatch",
            """
            CREATE OR REPLACE TABLE cmatch AS
            SELECT c.txn_id,
                   1 AS label_complaint,
                   any_value(k.category) AS complaint_category
            FROM cand c
            JOIN complaints k
              ON k.account_id = c.account_id
             AND abs(c.amount - k.stated_amount) < 1
             AND CAST(c.ts AS DATE) = CAST(k.stated_txn_date AS DATE)
            WHERE c.period = 'train'
            GROUP BY c.txn_id
            """,
        )
    else:
        con.execute(
            "CREATE OR REPLACE TABLE cmatch AS SELECT NULL::VARCHAR AS txn_id, "
            "NULL::INT AS label_complaint, NULL::VARCHAR AS complaint_category LIMIT 0"
        )


def build_static(con, available):
    """Step 5: account and customer attributes (one row per id)."""
    parts = []
    for t in ("accounts", "accounts_after"):
        if t in available:
            parts.append(
                f"SELECT account_id, customer_id, CAST(open_date AS TIMESTAMP) AS open_date, "
                f"product_family, scheme_type, mode_of_operation FROM {t}"
            )
    if parts:
        _step(
            con,
            "acct",
            f"""
            CREATE OR REPLACE TABLE acct AS
            SELECT account_id, any_value(customer_id) AS customer_id,
                   min(open_date) AS open_date, any_value(product_family) AS product_family,
                   any_value(scheme_type) AS scheme_type,
                   any_value(mode_of_operation) AS mode_of_operation
            FROM ({' UNION ALL '.join(parts)}) GROUP BY account_id
            """,
        )
    else:
        con.execute(
            "CREATE OR REPLACE TABLE acct AS SELECT NULL::VARCHAR account_id, "
            "NULL::VARCHAR customer_id, NULL::TIMESTAMP open_date, NULL::VARCHAR product_family, "
            "NULL::VARCHAR scheme_type, NULL::VARCHAR mode_of_operation LIMIT 0"
        )
    if "customers" in available:
        _step(
            con,
            "cust",
            """
            CREATE OR REPLACE TABLE cust AS
            SELECT customer_id,
                   any_value(CAST(dob AS TIMESTAMP)) AS dob,
                   any_value(gender) AS gender,
                   any_value(occupation) AS occupation,
                   any_value(rural_urban) AS rural_urban,
                   any_value(preferred_language) AS preferred_language,
                   any_value(customer_type) AS customer_type,
                   any_value(income_band) AS income_band,
                   any_value(CAST(declared_annual_income AS DOUBLE)) AS declared_annual_income
            FROM customers GROUP BY customer_id
            """,
        )
    else:
        con.execute(
            "CREATE OR REPLACE TABLE cust AS SELECT NULL::VARCHAR customer_id, "
            "NULL::TIMESTAMP dob, NULL::VARCHAR gender, NULL::VARCHAR occupation, "
            "NULL::VARCHAR rural_urban, NULL::VARCHAR preferred_language, "
            "NULL::VARCHAR customer_type, NULL::VARCHAR income_band, "
            "NULL::DOUBLE declared_annual_income LIMIT 0"
        )


def build_device_tables(con, available):
    """Step 6: device bindings, number changes, sessions (history-aware)."""
    if "bindings" in available:
        _step(
            con,
            "bind",
            """
            CREATE OR REPLACE TABLE bind AS
            SELECT account_id, CAST(bind_ts AS TIMESTAMP) AS bind_ts, bind_reason,
                   row_number() OVER (PARTITION BY account_id ORDER BY bind_ts) AS bind_seq
            FROM bindings WHERE bind_ts IS NOT NULL AND account_id IS NOT NULL
            """,
        )
    if "mobile_changes" in available:
        _step(
            con,
            "mchg",
            """
            CREATE OR REPLACE TABLE mchg AS
            SELECT customer_id, CAST(change_ts AS TIMESTAMP) AS change_ts, channel AS change_channel,
                   row_number() OVER (PARTITION BY customer_id ORDER BY change_ts) AS change_seq
            FROM mobile_changes WHERE change_ts IS NOT NULL
            """,
        )
    if "sessions" in available and "session_txn" in available:
        _step(
            con,
            "sess",
            f"""
            CREATE OR REPLACE TABLE sess AS
            SELECT session_id, account_id, ts AS start_ts,
                   active_call_flag, screen_share_flag, new_payee_added,
                   auth_method, events_count,
                   count(*) OVER (PARTITION BY account_id, device_id ORDER BY ts
                                  RANGE BETWEEN UNBOUNDED PRECEDING AND {PAST})
                       AS dev_prior_sessions,
                   count(*) OVER {_w('account_id', '24 HOURS')} AS sess_n_prev_24h
            FROM (SELECT *, CAST(start_ts AS TIMESTAMP) AS ts FROM sessions
                  WHERE start_ts IS NOT NULL)
            """,
        )
        _step(
            con,
            "stx",
            """
            CREATE OR REPLACE TABLE stx AS
            SELECT st.txn_id, arg_min(st.session_id, s.start_ts) AS session_id
            FROM session_txn st JOIN sess s USING (session_id)
            WHERE st.txn_id IN (SELECT txn_id FROM cand)
            GROUP BY st.txn_id
            """,
        )


def _mask_length(con):
    """Transactions hide UPI IDs as '**' + last k letters + '@handle'. Find k."""
    rows = con.execute(
        """
        SELECT mode(length(split_part(substr(cp_identifier, 3), '@', 1)))
        FROM cand WHERE cp_identifier LIKE '**%@%'
        """
    ).fetchall()
    return rows[0][0] if rows and rows[0][0] else None


def _mask(col, k):
    """SQL that hides a full UPI ID the same way the transactions do."""
    return (
        f"'**' || right(split_part({col}, '@', 1), {int(k)}) || '@' || split_part({col}, '@', 2)"
    )


def build_payee_links(con, available):
    """Step 7a: link each payment's payee to the D3 payee id (payee_ref).

    Two routes, because transactions hide the payee:
      network  D3 network lists account -> payee_ref with monthly totals.
               Match on account + month + amount total. Works for bank transfers too.
      mask     Hide each full UPI ID in the payee registry the way transactions do
               (zubairsyed83403@pst -> **83403@pst) and match. Only kept when the
               hidden ID points to exactly one payee at that bank.
    """
    # route 1: network
    if "network" in available:
        _step(
            con,
            "tagg",
            """
            CREATE OR REPLACE TABLE tagg AS
            SELECT account_id, cp_identifier,
                   date_diff('month', DATE '2024-04-01', CAST(ts AS DATE)) + 1 AS m1,
                   round(sum(amount)) AS amt
            FROM hist
            WHERE cp_identifier IS NOT NULL
              AND account_id IN (SELECT DISTINCT account_id FROM cand)
            GROUP BY 1, 2, 3
            """,
        )
        _step(
            con,
            "nw",
            """
            CREATE OR REPLACE TABLE nw AS
            SELECT account_id, payee_ref, TRY_CAST(month AS INT) AS m,
                   round(CAST(amount AS DOUBLE)) AS amt
            FROM network
            WHERE account_id IN (SELECT DISTINCT account_id FROM cand)
            """,
        )
        # Which month numbering does the network use? Try the two likely ones.
        best, best_n = 0, -1
        for off in (0, -1):
            n = con.execute(
                f"""
                SELECT count(*) FROM tagg t JOIN nw
                  ON nw.account_id = t.account_id AND nw.m = t.m1 + {off} AND nw.amt = t.amt
                WHERE hash(t.account_id) % 20 = 0
                """
            ).fetchall()[0][0]
            print(f"    network month offset {off:+d}: {n:,} sample matches")
            if n > best_n:
                best, best_n = off, n
        _step(
            con,
            "plink_net",
            f"""
            CREATE OR REPLACE TABLE plink_net AS
            SELECT account_id, cp_identifier,
                   arg_max(payee_ref, months) AS payee_ref, max(months) AS months_matched
            FROM (SELECT t.account_id, t.cp_identifier, nw.payee_ref, count(*) AS months
                  FROM tagg t JOIN nw
                    ON nw.account_id = t.account_id AND nw.m = t.m1 + {best}
                   AND nw.amt = t.amt
                  GROUP BY 1, 2, 3)
            GROUP BY 1, 2
            """,
        )

    # route 2: hidden UPI ID
    k = _mask_length(con) if "payees" in available else None
    if k:
        print(f"    hidden UPI IDs keep the last {k} letters")
        _step(
            con,
            "plink_mask",
            f"""
            CREATE OR REPLACE TABLE plink_mask AS
            SELECT bank_id, mask AS cp_identifier, any_value(payee_ref) AS payee_ref
            FROM (SELECT bank_id, payee_ref, {_mask('payee_identifier', k)} AS mask
                  FROM payees WHERE payee_identifier LIKE '%@%')
            WHERE mask IN (SELECT DISTINCT cp_identifier FROM cand)
            GROUP BY bank_id, mask
            HAVING count(DISTINCT payee_ref) = 1
            """,
        )

    has_net, has_mask = _exists(con, "plink_net"), _exists(con, "plink_mask")
    joins, ref = [], "CAST(NULL AS VARCHAR)"
    method = "CAST(NULL AS VARCHAR)"
    if has_net:
        joins.append(
            "LEFT JOIN plink_net pn ON pn.account_id = c.account_id "
            "AND pn.cp_identifier = c.cp_identifier"
        )
    if has_mask:
        joins.append(
            "LEFT JOIN plink_mask pm ON pm.bank_id = c.bank_id "
            "AND pm.cp_identifier = c.cp_identifier"
        )
    if has_net and has_mask:
        ref = "COALESCE(pn.payee_ref, pm.payee_ref)"
        method = ("CASE WHEN pn.payee_ref IS NOT NULL THEN 'network' "
                  "WHEN pm.payee_ref IS NOT NULL THEN 'mask' END")
    elif has_net:
        ref, method = "pn.payee_ref", "CASE WHEN pn.payee_ref IS NOT NULL THEN 'network' END"
    elif has_mask:
        ref, method = "pm.payee_ref", "CASE WHEN pm.payee_ref IS NOT NULL THEN 'mask' END"
    _step(
        con,
        "cand_l",
        f"""
        CREATE OR REPLACE TABLE cand_l AS
        SELECT c.*, {ref} AS payee_ref, {method} AS payee_link_method
        FROM cand c {' '.join(joins)}
        """,
    )
    drop(con, "tagg", "nw", "plink_net", "plink_mask")
    return k


def build_payee_registry(con, available, mask_len=None):
    """Step 7b: payee facts by payee_ref (UPI ID age, first seen, daily payers),
    and the negative registry (reported accounts / UPI IDs)."""
    if "payees" in available:
        _step(
            con,
            "preg",
            """
            CREATE OR REPLACE TABLE preg AS
            SELECT payee_ref,
                   any_value(payee_type) AS payee_type,
                   min(CAST(vpa_created_date AS TIMESTAMP)) AS vpa_created_date,
                   min(CAST(first_seen_ts AS TIMESTAMP)) AS first_seen_ts
            FROM payees
            WHERE payee_ref IN (SELECT DISTINCT payee_ref FROM cand_l)
            GROUP BY payee_ref
            """,
        )
        if "payee_daily" in available:
            _step(
                con,
                "pdp",
                """
                CREATE OR REPLACE TABLE pdp AS
                SELECT payee_ref, d, distinct_payers,
                       sum(distinct_payers) OVER (PARTITION BY payee_ref ORDER BY d
                           RANGE BETWEEN INTERVAL 6 DAYS PRECEDING AND CURRENT ROW) AS payers_7d
                FROM (SELECT payee_ref, CAST(date AS DATE) AS d,
                             sum(distinct_payers) AS distinct_payers
                      FROM payee_daily
                      -- shops never received fraud and fill most of this table
                      WHERE payee_ref IN (SELECT payee_ref FROM preg
                                          WHERE COALESCE(payee_type, '') <> 'merchant')
                      GROUP BY 1, 2)
                """,
            )
    if "negative" in available:
        # by payee_ref: full UPI ID in the negative list = full ID in the registry
        if "payees" in available:
            _step(
                con,
                "neg_ref",
                """
                CREATE OR REPLACE TABLE neg_ref AS
                SELECT p.payee_ref, min(CAST(n.listed_ts AS TIMESTAMP)) AS listed_ts
                FROM negative n JOIN payees p ON p.payee_identifier = n.vpa
                WHERE n.vpa IS NOT NULL GROUP BY 1
                """,
            )
        # by hidden UPI ID, for payments we could not link to a payee_ref
        if mask_len:
            _step(
                con,
                "neg_mask",
                f"""
                CREATE OR REPLACE TABLE neg_mask AS
                SELECT {_mask('vpa', mask_len)} AS mask,
                       min(CAST(listed_ts AS TIMESTAMP)) AS listed_ts
                FROM negative WHERE vpa LIKE '%@%' GROUP BY 1
                """,
            )


def _exists(con, name):
    q = f"SELECT count(*) FROM information_schema.tables WHERE table_name = '{name}'"
    return con.execute(q).fetchall()[0][0] > 0


def build_feature_table(con, source="cand_l", view="features"):
    """Step 8: a view joining everything into one row per payment of `source`."""
    has = {
        t: _exists(con, t)
        for t in ("bind", "mchg", "sess", "stx", "preg", "pdp", "neg_ref", "neg_mask")
    }

    joins, cols = [], []

    if has["bind"]:
        joins.append("ASOF LEFT JOIN bind b ON c.account_id = b.account_id AND c.ts > b.bind_ts")
        cols += [
            "date_diff('hour', b.bind_ts, c.ts) / 24.0 AS days_since_device_bind",
            "b.bind_reason AS last_bind_reason",
            "COALESCE(b.bind_seq, 0) AS n_device_binds_prior",
        ]
    if has["mchg"]:
        joins.append(
            "ASOF LEFT JOIN mchg m ON a.customer_id = m.customer_id AND c.ts > m.change_ts"
        )
        cols += [
            "date_diff('hour', m.change_ts, c.ts) / 24.0 AS days_since_mobile_change",
            "COALESCE(m.change_seq, 0) AS n_mobile_changes_prior",
        ]
    if has["sess"] and has["stx"]:
        joins.append("LEFT JOIN stx ON stx.txn_id = c.txn_id")
        joins.append("LEFT JOIN sess s ON s.session_id = stx.session_id")
        cols += [
            "CASE WHEN s.session_id IS NOT NULL THEN 1 ELSE 0 END AS has_session",
            "CAST(s.active_call_flag AS INT) AS sess_active_call",
            "CAST(s.screen_share_flag AS INT) AS sess_screen_share",
            "CAST(s.new_payee_added AS INT) AS sess_new_payee_added",
            "s.auth_method AS sess_auth_method",
            "CASE WHEN s.auth_method = 'OTP' THEN 1 WHEN s.session_id IS NULL THEN NULL "
            "ELSE 0 END AS sess_otp_login",
            "s.events_count AS sess_events_count",
            "CASE WHEN s.session_id IS NULL THEN NULL WHEN s.dev_prior_sessions = 0 THEN 1 "
            "ELSE 0 END AS sess_new_device",
            "s.sess_n_prev_24h AS sess_n_prev_24h",
            "CASE WHEN c.ts_precision = 'date' THEN NULL "
            "ELSE date_diff('second', s.start_ts, c.ts) END AS sess_secs_to_payment",
        ]
    else:
        cols += ["0 AS has_session"]
    if has["preg"]:
        joins.append("LEFT JOIN preg p ON p.payee_ref = c.payee_ref")
        cols += [
            "CASE WHEN p.vpa_created_date <= c.ts "
            "THEN date_diff('hour', p.vpa_created_date, c.ts) / 24.0 END AS payee_vpa_age_days",
            # first time anyone at this bank paid this payee (0 = never before)
            "CASE WHEN p.first_seen_ts IS NULL THEN NULL WHEN p.first_seen_ts < c.ts "
            "THEN date_diff('hour', p.first_seen_ts, c.ts) / 24.0 ELSE 0 END "
            "AS payee_bank_age_days",
            "p.payee_type AS payee_type",
        ]
        if has["pdp"]:
            joins.append(
                "ASOF LEFT JOIN pdp ON pdp.payee_ref = c.payee_ref "
                "AND CAST(c.ts AS DATE) > pdp.d"
            )
            cols += [
                "CASE WHEN c.payee_ref IS NULL THEN NULL "
                "WHEN date_diff('day', pdp.d, CAST(c.ts AS DATE)) <= 7 "
                "THEN pdp.payers_7d ELSE 0 END AS payee_daily_payers_7d",
                "CASE WHEN c.payee_ref IS NULL THEN NULL "
                "WHEN date_diff('day', pdp.d, CAST(c.ts AS DATE)) = 1 "
                "THEN pdp.distinct_payers ELSE 0 END AS payee_daily_payers_prev_day",
            ]
    neg_terms = []
    if has["neg_ref"]:
        joins.append("LEFT JOIN neg_ref nr ON nr.payee_ref = c.payee_ref")
        neg_terms.append("nr.listed_ts < c.ts")
    if has["neg_mask"]:
        joins.append("LEFT JOIN neg_mask nm ON nm.mask = c.cp_identifier")
        neg_terms.append("nm.listed_ts < c.ts")
    if neg_terms:
        cols += [
            f"CASE WHEN {' OR '.join(neg_terms)} THEN 1 ELSE 0 END AS payee_on_negative_list"
        ]

    extra = ",\n               ".join(cols)
    join_sql = "\n        ".join(joins)
    KNOWN = "CASE WHEN c.cp_identifier IS NULL THEN NULL ELSE"  # noqa: N806

    _step(
        con,
        "features",
        f"""
        CREATE OR REPLACE VIEW {view} AS
        SELECT
               -- ids and labels (not features)
               c.txn_id, c.account_id, c.bank_id, c.ts, c.ts_precision, c.period,
               c.is_fraud, c.report_date,
               COALESCE(cm.label_complaint, 0) AS label_complaint,
               cm.complaint_category,

               -- the payment itself
               c.amount, ln(1 + c.amount) AS log_amount, c.channel_std, c.cp_type, c.mcc,
               CASE WHEN c.ts_precision = 'date' THEN NULL ELSE hour(c.ts) END AS hour,
               CASE WHEN c.ts_precision = 'date' THEN NULL
                    WHEN hour(c.ts) < 6 THEN 1 ELSE 0 END AS is_night,
               dayofweek(c.ts) AS dow,

               -- 1. is this normal for you?
               c.acct_n_prior, c.acct_n_90d, c.acct_n_7d, c.acct_n_24h, c.acct_sum_24h,
               CASE WHEN c.ts_precision = 'date' THEN NULL ELSE c.acct_n_1h END AS acct_n_1h,
               CASE WHEN c.ts_precision = 'date' THEN NULL ELSE c.acct_sum_1h END AS acct_sum_1h,
               c.acct_avg_amt_90d, c.acct_max_amt_90d,
               c.amount / NULLIF(c.acct_avg_amt_90d, 0) AS amt_vs_avg_90d,
               c.amount / NULLIF(c.acct_max_amt_90d, 0) AS amt_vs_max_90d,
               date_diff('minute', c.acct_prev_ts, c.ts) / 60.0 AS hours_since_prev_debit,
               c.balance_after + c.amount AS balance_before,
               -- only meaningful when there was money in the account before paying
               CASE WHEN c.balance_after + c.amount > 0
                    THEN c.amount / (c.balance_after + c.amount) END AS share_of_balance,
               CASE WHEN c.balance_after IS NULL OR c.balance_after + c.amount <= 0 THEN NULL
                    WHEN c.balance_after < 0.1 * (c.balance_after + c.amount) THEN 1 ELSE 0 END
                   AS drains_balance,

               -- 2. who is receiving it?
               -- (empty payee ID = unknown: these stay NULL instead of lumping
               --  every unknown payee together as one "person")
               CASE WHEN c.cp_identifier IS NULL THEN NULL
                    WHEN c.pay_n_prior = 0 THEN 1 ELSE 0 END AS first_time_payee,
               {KNOWN} c.pay_n_prior END AS n_prior_to_payee,
               {KNOWN} date_diff('hour', c.pay_first_ts, c.ts) / 24.0 END
                   AS days_since_first_to_payee,
               {KNOWN} c.pay_n_24h END AS n_to_payee_24h,
               {KNOWN} c.pay_sum_24h END AS sum_to_payee_24h,
               {KNOWN} c.pay_sum_7d END AS sum_to_payee_7d,
               c.acct_new_payees_24h, c.acct_new_payees_7d, c.acct_amt_to_young_payees_7d,
               {KNOWN} c.payee_n_prior END AS payee_n_prior,
               {KNOWN} c.payee_n_7d END AS payee_n_7d,
               {KNOWN} c.payee_new_payers_7d END AS payee_new_payers_7d,
               {KNOWN} c.payee_new_payers_24h END AS payee_new_payers_24h,
               c.payee_ref, c.payee_link_method,

               -- account and customer (static facts)
               date_diff('day', a.open_date, c.ts) AS account_age_days,
               a.product_family, a.scheme_type,
               date_diff('year', u.dob, c.ts) AS customer_age,
               u.gender, u.occupation, u.rural_urban, u.preferred_language,
               u.customer_type, u.income_band, u.declared_annual_income,

               -- 3 + 4. phone, device and session signals
               {extra}
        FROM {source} c
        LEFT JOIN cmatch cm ON cm.txn_id = c.txn_id
        LEFT JOIN acct a ON a.account_id = c.account_id
        LEFT JOIN cust u ON u.customer_id = a.customer_id
        {join_sql}
        """,
        log=False,  # a view: counting it would compute everything twice
    )
    print(f"  {view} view ready over {source}")


def write_outputs(con, out_dir, neg_rate, include_eval=True):
    """Step 9: pick the rows first, then join features onto just those rows.
    train: every fraud / complaint match + a share of normal payments (with weights)
    eval:  every candidate payment in the leaderboard window"""
    keep = int(neg_rate * 1_000_000)
    _step(
        con,
        "cand_train",
        f"""
        CREATE OR REPLACE TABLE cand_train AS
        SELECT * FROM cand_l
        WHERE period = 'train'
          AND (is_fraud = 1 OR txn_id IN (SELECT txn_id FROM cmatch)
               OR (hash(txn_id) % 1000000) < {keep})
        """,
    )
    build_feature_table(con, "cand_train", "features_train_v")
    train_path = f"{out_dir}/features_train.parquet"
    con.execute(
        f"""
        COPY (
            SELECT *,
                   CAST(CASE WHEN is_fraud = 1 OR label_complaint = 1 THEN 1.0
                             ELSE {1.0 / neg_rate} END AS DOUBLE) AS sample_weight
            FROM features_train_v
        ) TO '{train_path}' (FORMAT PARQUET)
        """
    )
    print(f"  wrote {train_path}")
    drop(con, "cand_train")
    if include_eval:
        con.execute(
            f"""
            CREATE OR REPLACE VIEW cand_eval AS SELECT * FROM cand_l
            WHERE period = 'eval'
              AND ts BETWEEN TIMESTAMP '{config.EVAL_START}' AND TIMESTAMP '{config.EVAL_END}'
            """
        )
        build_feature_table(con, "cand_eval", "features_eval_v")
        eval_path = f"{out_dir}/features_eval.parquet"
        con.execute(f"COPY (SELECT * FROM features_eval_v) TO '{eval_path}' (FORMAT PARQUET)")
        print(f"  wrote {eval_path}")
    return train_path


def diagnostics(con, out_dir, include_eval=True):
    """Checks that the joins and features behave as expected (read from the output
    files; 'all' shares use sample weights so they describe every payment)."""
    con.execute(
        f"CREATE OR REPLACE VIEW dtr AS SELECT * FROM read_parquet('{out_dir}/features_train.parquet')"
    )
    W = "sample_weight"  # noqa: N806

    def share(expr):
        return (f"round(sum(({expr}) * {W}) / sum({W}), 4), "
                f"round(avg(CASE WHEN is_fraud = 1 THEN ({expr}) END), 4)")

    known = lambda col: f"CASE WHEN {col} IS NOT NULL THEN 1 ELSE 0 END"  # noqa: E731
    checks = {
        "train payments (~all, weighted) / rows written": (
            f"SELECT round(sum({W})), count(*) FROM dtr"
        ),
        "reported frauds in train": "SELECT sum(is_fraud) FROM dtr",
        "complaint-matched (all / not already fraud)": (
            "SELECT sum(label_complaint), sum(CASE WHEN is_fraud = 0 THEN label_complaint END) "
            "FROM dtr"
        ),
        "share first-time payee (all / fraud)": (
            f"SELECT {share('COALESCE(first_time_payee, 0)')} FROM dtr"
        ),
        "payments with an app session (all / fraud)": f"SELECT {share('has_session')} FROM dtr",
        "payee linked: share (all / fraud)": f"SELECT {share(known('payee_ref'))} FROM dtr",
        "payee linked by channel x method (rows, frauds)": (
            "SELECT channel_std, payee_link_method, count(*) n, sum(is_fraud) frauds "
            "FROM dtr WHERE cp_type = 'individual' GROUP BY 1, 2 ORDER BY 1, 2"
        ),
        "unknown payee (empty ID) by bank, weighted": (
            f"SELECT bank_id, round(sum({W})) FROM dtr WHERE first_time_payee IS NULL "
            "GROUP BY 1 ORDER BY 1"
        ),
    }
    cols = {r[0] for r in con.execute("DESCRIBE dtr").fetchall()}
    if "payee_vpa_age_days" in cols:
        checks["UPI ID age known (all / fraud)"] = (
            f"SELECT {share(known('payee_vpa_age_days'))} FROM dtr"
        )
    if "payee_on_negative_list" in cols:
        checks["payments to negative-list payees (weighted all / fraud)"] = (
            f"SELECT round(sum(payee_on_negative_list * {W})), "
            "sum(CASE WHEN is_fraud = 1 THEN payee_on_negative_list END) FROM dtr"
        )
    checks["duplicate txn_id in train file"] = "SELECT count(*) - count(DISTINCT txn_id) FROM dtr"
    if include_eval:
        con.execute(
            f"CREATE OR REPLACE VIEW dev AS "
            f"SELECT * FROM read_parquet('{out_dir}/features_eval.parquet')"
        )
        checks["eval payments / duplicate txn_id"] = (
            "SELECT count(*), count(*) - count(DISTINCT txn_id) FROM dev"
        )
    for label, sql in checks.items():
        try:
            rows = con.execute(sql).fetchall()
            print(f"  {label:<52} {rows if len(rows) > 1 else rows[0]}")
        except Exception as e:  # noqa: BLE001
            print(f"  {label:<52} failed: {e}")
