"""
S5 scam artefacts: calls and SMS to customers, and a fraud-risk tier (FRI) per phone
number. Turns them into "what happened on your phone just before this payment" clues.

Every clue uses only calls and messages that arrived STRICTLY BEFORE the payment, so
the same clue can be computed live. Meridian payments (date only, no time) get NULL.

Clues added (all start with s5_):
    s5_mins_since_call          minutes since the last call to this customer
    s5_calls_24h                calls in the last 24 hours
    s5_last_call_secs           how long that last call lasted
    s5_call_ongoing             the last call was still going on when paying
    s5_mins_since_risky_call    minutes since the last call from a high-risk (FRI) number
    s5_risky_calls_24h          calls from high-risk numbers in the last 24 hours
    s5_mins_since_new_caller    minutes since a call from a number that had never
                                called this customer before (an "unknown caller")
    s5_sms_24h                  SMS in the last 24 hours
    s5_mins_since_sms_link      minutes since an SMS link (clicked, if S5 says so)
    s5_sms_links_24h            SMS links in the last 24 hours
    s5_risky_sms_24h            SMS from high-risk numbers in the last 24 hours
    s5_risky_call_30m, s5_new_caller_30m, s5_sms_link_60m   yes/no versions for reasons

We have not seen the real S5 column names, so they are matched from the lists in
COLUMN_GUESSES below. `scripts/08_s5_features.py --inspect` prints what was matched;
if a guess is wrong, fix the list here.
"""

import glob
import os
import re

from .db import print_table, query

# For each role: exact names to try first, then name fragments.
COLUMN_GUESSES = {
    "customer": (["customer_id", "cust_id", "victim_customer_id", "customer_ref"], ["customer"]),
    "account": (["account_id", "acct_id"], ["account"]),
    "txn": (["txn_id", "linked_txn_id", "transaction_id"], ["txn"]),
    # before ts, so a 'flagged_ts' column is read as the flag date, not the event time
    "tier_since": (["fri_tier_date", "tier_date", "flagged_ts", "flag_date", "listed_ts",
                    "first_flagged_ts", "tier_since", "fri_since", "fri_updated_ts"],
                   ["flag", "listed"]),
    "ts": (["call_ts", "start_ts", "call_start_ts", "msg_ts", "sms_ts", "sent_ts",
            "received_ts", "event_ts", "ts", "timestamp", "datetime"], ["_ts", "time"]),
    "number": (["caller_number", "from_number", "caller_id", "sender", "sender_id",
                "sender_number", "phone_number", "msisdn", "number", "phone_id",
                "caller_phone_id", "number_id", "phone_ref", "number_ref"],
               ["caller", "sender", "msisdn", "phone", "number"]),
    "tier": (["fri_tier", "fri", "fri_risk_tier", "risk_tier", "tier", "risk_level"],
             ["fri", "tier"]),
    "duration": (["duration_sec", "duration_s", "duration_secs", "call_duration_sec",
                  "call_duration", "duration"], ["duration"]),
    "known": (["is_known_contact", "in_contacts", "known_contact", "is_contact",
               "saved_contact"], ["contact"]),
    "clicked": (["link_clicked", "clicked", "url_clicked", "is_clicked", "click_flag"],
                ["click"]),
    "link": (["has_link", "contains_link", "has_url", "link_flag", "url", "link"],
             ["link", "url"]),
}

TEXT_EXT = (".csv", ".csv.gz", ".tsv")

S5_COLUMNS = [
    "s5_mins_since_call", "s5_calls_24h", "s5_last_call_secs", "s5_call_ongoing",
    "s5_mins_since_risky_call", "s5_risky_calls_24h", "s5_mins_since_new_caller",
    "s5_sms_24h", "s5_mins_since_sms_link", "s5_sms_links_24h", "s5_risky_sms_24h",
    "s5_risky_call_30m", "s5_new_caller_30m", "s5_sms_link_60m",
]


# ------------------------------------------------------------------ finding S5
def find_s5_dir(cli_path=None, d5_base=None):
    """The S5 folder: the path given, else a folder named like S5/scam inside the D5
    folder or anywhere under /kaggle/input."""
    if cli_path:
        return cli_path if os.path.isdir(cli_path) else None
    roots = [r for r in [d5_base, "/kaggle/input", "."] if r and os.path.isdir(r)]
    pat = re.compile(r"(^|[^a-z0-9])s5([^0-9]|$)|scam", re.I)
    for root in roots:
        for depth in range(1, 5):
            for d in sorted(glob.glob(os.path.join(root, *["*"] * depth))):
                if os.path.isdir(d) and pat.search(os.path.basename(d)):
                    return d
    return None


def list_tables(s5_dir):
    """{name: read expression} for every parquet/csv table (file or folder) in S5."""
    tables = {}
    for path in sorted(glob.glob(os.path.join(s5_dir, "**", "*"), recursive=True)):
        low = path.lower()
        if os.path.isfile(path) and low.endswith(".parquet"):
            parent = os.path.dirname(path)
            # a folder of parquet parts counts as one table
            parts = glob.glob(os.path.join(parent, "*.parquet"))
            if len(parts) > 1 and parent != s5_dir:
                key = os.path.relpath(parent, s5_dir)
                tables[key] = f"read_parquet('{parent}/**/*.parquet', union_by_name = true)"
            else:
                key = os.path.relpath(path, s5_dir)
                tables[key] = f"read_parquet('{path}')"
        elif os.path.isfile(path) and low.endswith(TEXT_EXT):
            tables[os.path.relpath(path, s5_dir)] = f"read_csv_auto('{path}')"
    return tables


def _kind(name, cols):
    n = name.lower()
    if "call" in n:
        return "calls"
    if any(k in n for k in ("sms", "message", "msg", "text")):
        return "messages"
    if any(k in n for k in ("number", "phone", "fri", "msisdn")):
        return "numbers"
    # fall back on columns
    if pick(cols, "duration"):
        return "calls"
    if pick(cols, "link") or pick(cols, "clicked"):
        return "messages"
    if pick(cols, "tier") and not pick(cols, "ts"):
        return "numbers"
    return None


def pick(cols, role, exclude=()):
    """Best matching column for a role, or None."""
    exact, frags = COLUMN_GUESSES[role]
    low = {c.lower(): c for c in cols if c not in exclude}
    for e in exact:
        if e in low:
            return low[e]
    for f in frags:
        for lc, c in low.items():
            if f in lc:
                return c
    return None


def describe(con, expr):
    return [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {expr}").fetchall()]


def register(con, s5_dir, verbose=True):
    """Create views s5_calls / s5_messages / s5_numbers. Returns {kind: column map}."""
    found = {}
    for name, expr in list_tables(s5_dir).items():
        cols = describe(con, expr)
        kind = _kind(name, cols)
        if verbose:
            print(f"  {name}: {kind or 'not used'} ({len(cols)} columns)")
        if kind is None or kind in found:
            continue
        roles = {}
        for role in COLUMN_GUESSES:
            c = pick(cols, role, exclude=set(roles.values()))
            if c:
                roles[role] = c
        if kind == "numbers":
            roles.pop("customer", None)
            roles.pop("account", None)
        con.execute(f"CREATE OR REPLACE VIEW s5_{kind} AS SELECT * FROM {expr}")
        found[kind] = {"table": name, "columns": cols, "roles": roles}
    if verbose:
        for w in warnings(found):
            print(f"  WARNING: {w}")
    return found


def warnings(found):
    """Things that silently switch clues off, so they are visible in the log."""
    out = []
    calls, msgs, nums = found.get("calls"), found.get("messages"), found.get("numbers")
    if calls and "tier" not in calls["roles"]:
        if not nums or "tier" not in nums["roles"]:
            out.append("no FRI tier found: risky-call clues will be 0")
        elif "number" not in calls["roles"] or "number" not in nums["roles"]:
            out.append("cannot link calls to the numbers table: risky-call clues will be 0")
        elif "tier_since" not in nums["roles"]:
            out.append("FRI tier has no 'flagged since' date: risky clues are OFF for the "
                       "model (hindsight risk); --snapshot-tier turns them on")
    if calls and "tier" in calls["roles"]:
        out.append("FRI tier is on the call rows with no date: risky clues are OFF for the "
                   "model unless --snapshot-tier")
    if calls and "number" not in calls["roles"] and "known" not in calls["roles"]:
        out.append("no caller number: unknown-caller clues will be 0")
    if msgs and "link" not in msgs["roles"]:
        out.append("no link column in messages: SMS-link clues will be 0")
    return out


# ------------------------------------------------------------------ events
def _risky_sql(tier):
    """FRI tier text or number -> TRUE when high risk ('High', 'Very High', 3...)."""
    t = f"lower(CAST({tier} AS VARCHAR))"
    return (f"(({t} LIKE '%high%' AND {t} NOT LIKE '%low%') OR {t} LIKE '%critical%' "
            f"OR {t} LIKE '%severe%' OR TRY_CAST({tier} AS DOUBLE) >= 3)")


def _flag_sql(col):
    t = f"lower(CAST({col} AS VARCHAR))"
    return f"({t} IN ('true', '1', 'yes', 'y', 't'))"


def build_events(con, found, key, snapshot_tier=False):
    """One table s5_ev(cust, ts, kind, dur): every call and SMS as an event.
    key = 'customer' or 'account', whichever S5 and the payments share.

    "Risky" needs to know the number was flagged BEFORE the event. If S5 only gives
    the tier as of the data cut (no date), it may include hindsight (numbers flagged
    because of these very scams), so risky clues stay off unless snapshot_tier=True
    (used by --inspect to show an upper bound, never for the model by default)."""
    nums = found.get("numbers")
    parts = []
    for kind in ("calls", "messages"):
        f = found.get(kind)
        if not f:
            continue
        if key not in f["roles"] or "ts" not in f["roles"]:
            print(f"  WARNING: {kind} skipped: no {key} id or no time column "
                  f"(matched {f['roles']}). Its clues will be 0.")
            continue
        r = f["roles"]
        num = f"CAST(e.\"{r['number']}\" AS VARCHAR)" if "number" in r else "NULL"
        # tier: on the event itself, else from the numbers table (only if it was
        # already flagged before the event when the table says since when)
        if "tier" in r:
            # a tier on the call row may also be as of the data cut: same rule
            risky = _risky_sql(f'e."{r["tier"]}"') if snapshot_tier else "FALSE"
            join = ""
        elif nums and "number" in r and "number" in nums["roles"] and "tier" in nums["roles"]:
            nr = nums["roles"]
            # a number may have several rows (tier history): keep only its risky rows,
            # and with a date, the first time it was flagged risky
            tier_col = f'"{nr["tier"]}"'
            since = (f"min(TRY_CAST(\"{nr['tier_since']}\" AS TIMESTAMP))"
                     if "tier_since" in nr else "CAST(NULL AS TIMESTAMP)")
            join = (f"LEFT JOIN (SELECT CAST(\"{nr['number']}\" AS VARCHAR) AS num, "
                    f"{since} AS since FROM s5_numbers "
                    f"WHERE {_risky_sql(tier_col)} GROUP BY 1) n "
                    f"ON n.num = {num}")
            if "tier_since" in nr:
                # flagged strictly before the call; no date -> not risky
                risky = f"(n.since < CAST(e.\"{r['ts']}\" AS TIMESTAMP))"
            elif snapshot_tier:
                risky = "(n.num IS NOT NULL)"
            else:
                risky = "FALSE"
        else:
            risky, join = "FALSE", ""
        dur = (f"TRY_CAST(e.\"{r['duration']}\" AS DOUBLE)"
               if kind == "calls" and "duration" in r else "NULL")
        if kind == "calls":
            known = _flag_sql(f'e."{r["known"]}"') if "known" in r else None
            link = "FALSE"
        else:
            known = None
            # the message had a link (known when it arrives). A "clicked" flag is not
            # used: it has no time, so the click may have come after the payment.
            if "link" in r:
                lc = f'e."{r["link"]}"'
                link = (f"({_flag_sql(lc)} OR (CAST({lc} AS VARCHAR) LIKE '%.%' "
                        f"AND CAST({lc} AS VARCHAR) NOT IN ('0', '1')))")
            else:
                link = "FALSE"
        parts.append(f"""
            SELECT CAST(e."{r[key]}" AS VARCHAR) AS cust,
                   CAST(e."{r['ts']}" AS TIMESTAMP) AS ts,
                   '{kind}' AS src, {num} AS num, COALESCE({risky}, FALSE) AS risky,
                   {dur} AS dur, {known if known else 'NULL'} AS known,
                   COALESCE({link}, FALSE) AS link
            FROM s5_{kind} e {join}
            WHERE e."{r[key]}" IS NOT NULL AND e."{r['ts']}" IS NOT NULL""")
    if not parts:
        return False
    con.execute(f"CREATE OR REPLACE TABLE s5_raw AS {' UNION ALL '.join(parts)}")
    # unknown caller = the phone says it is not a contact, or else the first time this
    # number ever called this customer
    con.execute("""
        CREATE OR REPLACE TABLE s5_ev AS
        SELECT cust, ts, 'call' AS kind, dur FROM s5_raw WHERE src = 'calls'
        UNION ALL SELECT cust, ts, 'risky_call', dur FROM s5_raw WHERE src = 'calls' AND risky
        UNION ALL SELECT cust, ts, 'new_caller', dur FROM (
            SELECT *, row_number() OVER (PARTITION BY cust, num ORDER BY ts) AS k
            FROM s5_raw WHERE src = 'calls')
          WHERE (known IS NOT NULL AND NOT known) OR (known IS NULL AND num IS NOT NULL AND k = 1)
        UNION ALL SELECT cust, ts, 'sms', NULL FROM s5_raw WHERE src = 'messages'
        UNION ALL SELECT cust, ts, 'sms_link', NULL FROM s5_raw WHERE src = 'messages' AND link
        UNION ALL SELECT cust, ts, 'risky_sms', NULL FROM s5_raw
                  WHERE src = 'messages' AND risky
    """)
    con.execute("DROP TABLE s5_raw")
    return True


# ------------------------------------------------------------------ clues per payment
def compute_features(con, pay_sql, out="s5_feat"):
    """pay_sql: SELECT with txn_id, cust, ts, ts_precision. Creates table `out`."""
    con.execute(f"""
        CREATE OR REPLACE TABLE s5_pay AS
        SELECT txn_id, cust, CAST(ts AS TIMESTAMP) AS ts,
               CAST(ts AS TIMESTAMP) - INTERVAL 24 HOURS AS ts_24h,
               COALESCE(ts_precision, '') = 'date' AS no_time
        FROM ({pay_sql})
    """)
    sel, joins = [], []
    for kind in ("call", "risky_call", "new_caller", "sms", "sms_link", "risky_sms"):
        con.execute(f"""
            CREATE OR REPLACE TABLE s5_k_{kind} AS
            SELECT cust, ts, max(dur) AS dur, max(n) AS n FROM (
                SELECT cust, ts, dur, count(*) OVER (PARTITION BY cust ORDER BY ts
                    RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS n
                FROM s5_ev WHERE kind = '{kind}') GROUP BY cust, ts
        """)
        a, b = f"a_{kind}", f"b_{kind}"
        # last event strictly before the payment, and the last one before ts - 24h
        joins.append(f"ASOF LEFT JOIN s5_k_{kind} {a} ON {a}.cust = p.cust AND p.ts > {a}.ts")
        joins.append(f"ASOF LEFT JOIN s5_k_{kind} {b} ON {b}.cust = p.cust AND p.ts_24h >= {b}.ts")
        sel.append(f"date_diff('second', {a}.ts, p.ts) / 60.0 AS m_{kind}")
        sel.append(f"COALESCE({a}.n, 0) - COALESCE({b}.n, 0) AS n24_{kind}")
        if kind == "call":
            # an ongoing call's final length is not known yet: cap at time elapsed
            sel.append(f"CASE WHEN {a}.dur IS NULL THEN NULL "
                       f"ELSE least({a}.dur, date_diff('second', {a}.ts, p.ts)) END AS last_dur")
            sel.append(f"CASE WHEN {a}.ts IS NULL THEN 0 WHEN {a}.dur IS NULL THEN NULL "
                       f"WHEN {a}.ts + to_seconds(CAST({a}.dur AS BIGINT)) > p.ts THEN 1 "
                       "ELSE 0 END AS ongoing")
    con.execute(f"""
        CREATE OR REPLACE TABLE s5_tmp AS
        SELECT p.txn_id, p.no_time, {', '.join(sel)}
        FROM s5_pay p {' '.join(joins)}
    """)

    def nn(expr):  # no time of day -> unknown
        return f"CASE WHEN no_time THEN NULL ELSE {expr} END"

    con.execute(f"""
        CREATE OR REPLACE TABLE {out} AS
        SELECT txn_id,
               {nn('m_call')} AS s5_mins_since_call,
               {nn('n24_call')} AS s5_calls_24h,
               {nn('last_dur')} AS s5_last_call_secs,
               {nn('ongoing')} AS s5_call_ongoing,
               {nn('m_risky_call')} AS s5_mins_since_risky_call,
               {nn('n24_risky_call')} AS s5_risky_calls_24h,
               {nn('m_new_caller')} AS s5_mins_since_new_caller,
               {nn('n24_sms')} AS s5_sms_24h,
               {nn('m_sms_link')} AS s5_mins_since_sms_link,
               {nn('n24_sms_link')} AS s5_sms_links_24h,
               {nn('n24_risky_sms')} AS s5_risky_sms_24h,
               {nn('CASE WHEN m_risky_call <= 30 THEN 1 ELSE 0 END')} AS s5_risky_call_30m,
               {nn('CASE WHEN m_new_caller <= 30 THEN 1 ELSE 0 END')} AS s5_new_caller_30m,
               {nn('CASE WHEN m_sms_link <= 60 THEN 1 ELSE 0 END')} AS s5_sms_link_60m
        FROM s5_tmp
    """)
    for kind in ("call", "risky_call", "new_caller", "sms", "sms_link", "risky_sms"):
        con.execute(f"DROP TABLE IF EXISTS s5_k_{kind}")
    con.execute("DROP TABLE IF EXISTS s5_tmp")
    con.execute("DROP TABLE IF EXISTS s5_pay")


def lift_table(con, src, weight="sample_weight"):
    """Fraud lift of the yes/no S5 clues, from a table with is_fraud and weights."""
    tests = {
        "risky-number call in the 30 min before": "s5_risky_call_30m = 1",
        "unknown caller in the 30 min before": "s5_new_caller_30m = 1",
        "SMS link in the 60 min before": "s5_sms_link_60m = 1",
        "call still going on when paying": "s5_call_ongoing = 1",
        "any call in the 30 min before": "s5_mins_since_call <= 30",
        "any call in the last 24h": "s5_calls_24h >= 1",
        "risky-number SMS in the last 24h": "s5_risky_sms_24h >= 1",
    }
    base = con.execute(f"SELECT sum(is_fraud) / sum({weight}) FROM {src}").fetchall()[0][0]
    rows = []
    for label, cond in tests.items():
        r = con.execute(f"""
            SELECT sum(CASE WHEN {cond} THEN {weight} END),
                   sum(CASE WHEN {cond} THEN is_fraud END),
                   sum(CASE WHEN {cond} THEN is_fraud END) / NULLIF(sum(CASE WHEN {cond}
                       THEN {weight} END), 0)
            FROM {src}""").fetchall()[0]
        n, fr, rate = r
        lift = round(rate / base, 1) if rate and base else None
        rows.append((label, round(n or 0), int(fr or 0), lift))
    print_table(["signal", "payments (weighted)", "frauds", "lift"], rows)
    return rows


__all__ = ["find_s5_dir", "register", "build_events", "compute_features", "lift_table",
           "S5_COLUMNS", "query"]
