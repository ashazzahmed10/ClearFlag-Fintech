"""
A tiny fake dataset with the same folders and columns as the FIH26 D5 sample.
Used by the tests and CI so the pipeline can run without the real data.

Account 'ACC_KNOWN' has a hand-made history with known answers:
    payees: A = **aaaaa@pst, B = **bbbbb@pst, NEW = **ewguy@pst (full ID personewguy@pst,
    UPI ID created 2025-01-10, on the negative list from 2025-01-11)
    2025-01-10 10:00:00  K1  500 to A          (first time)
    2025-01-10 10:00:00  K2  300 to B          (same second as K1, first time)
    2025-01-10 10:30:00  K3  200 to A          (2nd to A; 2 debits in last hour)
    2025-01-12 09:00:00  K4  9000 to NEW       (first time; fraud; on a call)
    2025-02-01 12:00:00  K6  100 to A          (account already overdrawn: balance -500)
    2025-02-02 12:00:00  K7  700 IMPS, no payee ID (unknown payee)
    2025-02-03 12:00:00  K8  800 IMPS, no payee ID (still unknown, not a "repeat")
    2025-11-05 12:00:00  K5  100 to A          (eval period)
"""

import os

import duckdb

BANKS = [
    ("BNK_SAH", "Sahyadri National Bank", "PSB", "second"),
    ("BNK_MER", "Meridian Bank", "private", "date"),
    ("BNK_DCB", "Deccan Urban Co-operative Bank", "UCB", "minute"),
]


def make_mock(root, n_accounts=300, n_txn=40000, seed=7):
    """Write the mock dataset under `root`. Returns root."""
    for d in [
        "reference", "labels_train", "customers", "devices/sessions",
        "devices/session_txn", "devices/bindings", "payees",
    ] + [f"transactions/harmonised/{b[0]}" for b in BANKS]:
        os.makedirs(os.path.join(root, d), exist_ok=True)

    with open(os.path.join(root, "reference/banks.csv"), "w") as f:
        f.write("bank_id,bank_name,bank_type,ifsc_prefix\n")
        for b in BANKS:
            f.write(f"{b[0]},{b[1]},{b[2]},X\n")

    con = duckdb.connect()
    con.execute(f"SELECT setseed({seed / 100})")
    p = lambda rel: os.path.join(root, rel)  # noqa: E731

    # ---------------------------------------------------------- transactions
    for bi, (bank, _, _, prec) in enumerate(BANKS):
        ts_expr = (
            "date_trunc('day', base_ts)" if prec == "date"
            else "date_trunc('minute', base_ts)" if prec == "minute" else "base_ts"
        )
        # payee IDs look like the real data: shops by name, UPI IDs hidden as
        # '**' + last 5 letters + '@handle', bank transfers as IFSC/XXXX1234,
        # and Meridian bank transfers with no payee at all
        con.execute(f"""
            COPY (
              SELECT txn_id, bank_id, account_id, txn_ts, ts_precision, amount, dc,
                     channel_std, status_std,
                     CASE WHEN is_shop THEN 'SHOP ' || (key % 37)
                          WHEN channel_std = 'UPI' THEN '**' || lpad(CAST(key AS VARCHAR), 5, '0')
                                                        || '@okb'
                          WHEN '{bank}' = 'BNK_MER' THEN ''
                          ELSE 'IFSC0' || key || '/XXXX' || lpad(CAST(key % 9999 AS VARCHAR), 4, '0')
                     END AS cp_identifier,
                     CASE WHEN is_shop THEN 'merchant' ELSE 'individual' END AS cp_type,
                     mcc, balance_after, is_system_entry
              FROM (
                SELECT 'T{bi}_' || i AS txn_id, '{bank}' AS bank_id,
                       'ACC_{bi}_' || (i % {n_accounts // 3}) AS account_id,
                       {ts_expr} AS txn_ts, '{prec}' AS ts_precision,
                       round(50 + random() * 3000, 2) AS amount,
                       CASE WHEN i % 3 = 0 THEN 'C' ELSE 'D' END AS dc,
                       CASE WHEN i % 10 < 6 THEN 'UPI' WHEN i % 10 = 6 THEN 'IMPS'
                            WHEN i % 10 = 7 THEN 'ATM' WHEN i % 10 = 8 THEN 'POS'
                            ELSE 'CHARGES' END AS channel_std,
                       CASE WHEN i % 50 = 0 THEN 'FAILED' ELSE 'SUCCESS' END AS status_std,
                       i % 37 + (i % {n_accounts // 3}) * 3 AS key,
                       i % 4 = 0 AS is_shop,
                       NULL::VARCHAR AS mcc,
                       CASE WHEN '{prec}' = 'date' THEN NULL ELSE round(random() * 50000, 2) END
                           AS balance_after,
                       (i % 10 = 9) AS is_system_entry
                FROM (SELECT i, TIMESTAMP '2024-04-01' + to_seconds(i * 1500 + {bi} * 7) AS base_ts
                      FROM range({n_txn}) r(i)))
            ) TO '{p(f"transactions/harmonised/{bank}/part-0.parquet")}' (FORMAT PARQUET)
        """)

    # hand-made account with known answers
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
          ('K1','BNK_SAH','ACC_KNOWN',TIMESTAMP '2025-01-10 10:00:00','second',500.0,'D','UPI',
           'SUCCESS','**aaaaa@pst','individual',NULL,10000.0,false),
          ('K2','BNK_SAH','ACC_KNOWN',TIMESTAMP '2025-01-10 10:00:00','second',300.0,'D','UPI',
           'SUCCESS','**bbbbb@pst','individual',NULL,9700.0,false),
          ('K3','BNK_SAH','ACC_KNOWN',TIMESTAMP '2025-01-10 10:30:00','second',200.0,'D','UPI',
           'SUCCESS','**aaaaa@pst','individual',NULL,9500.0,false),
          ('K4','BNK_SAH','ACC_KNOWN',TIMESTAMP '2025-01-12 09:00:00','second',9000.0,'D','UPI',
           'SUCCESS','**ewguy@pst','individual',NULL,500.0,false),
          ('K5','BNK_SAH','ACC_KNOWN',TIMESTAMP '2025-11-05 12:00:00','second',100.0,'D','UPI',
           'SUCCESS','**aaaaa@pst','individual',NULL,400.0,false),
          ('K6','BNK_SAH','ACC_KNOWN',TIMESTAMP '2025-02-01 12:00:00','second',100.0,'D','UPI',
           'SUCCESS','**aaaaa@pst','individual',NULL,-500.0,false),
          ('K7','BNK_SAH','ACC_KNOWN',TIMESTAMP '2025-02-02 12:00:00','second',700.0,'D','IMPS',
           'SUCCESS','','individual',NULL,5000.0,false),
          ('K8','BNK_SAH','ACC_KNOWN',TIMESTAMP '2025-02-03 12:00:00','second',800.0,'D','IMPS',
           'SUCCESS','','individual',NULL,4200.0,false)
        ) t(txn_id,bank_id,account_id,txn_ts,ts_precision,amount,dc,channel_std,status_std,
            cp_identifier,cp_type,mcc,balance_after,is_system_entry))
        TO '{p("transactions/harmonised/BNK_SAH/part-known.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        CREATE VIEW txn AS SELECT * FROM
        read_parquet('{p("transactions/harmonised/**/*.parquet")}', union_by_name=true)
    """)

    # ---------------------------------------------------------- labels
    con.execute(f"""
        COPY (
          SELECT txn_id, txn_ts + INTERVAL 3 DAY AS report_date FROM txn
          WHERE dc = 'D' AND status_std = 'SUCCESS' AND channel_std IN ('UPI','IMPS')
            AND NOT is_system_entry AND txn_ts < TIMESTAMP '2025-09-01'
            AND hash(txn_id) % 300 = 0
          UNION ALL SELECT 'K4', TIMESTAMP '2025-01-13'
        ) TO '{p("labels_train/fraud_transactions_reported.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT 'CMP1' complaint_id, 'BNK_SAH' bank_id, 'ACC_KNOWN' account_id,
                     TIMESTAMP '2025-01-14' complaint_ts, 'branch' channel,
                     'threat call / arrest' category, 'RRN1' stated_rrn, 9000.0 stated_amount,
                     TIMESTAMP '2025-01-12' stated_txn_date)
        TO '{p("labels_train/complaints.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT 'ACC_0_1' account_id, TIMESTAMP '2025-02-01' flag_date, 'bank' source)
        TO '{p("labels_train/mule_flags_BNK_SAH.parquet")}' (FORMAT PARQUET)
    """)

    # ---------------------------------------------------------- customers / accounts
    con.execute(f"""
        COPY (
          SELECT account_id, 'CUST_' || account_id AS customer_id, any_value(bank_id) bank_id,
                 'BR1' branch_id, 'N' native_acct_no, 'SA' product_family, 'P1' product_code,
                 'regular' scheme_type, TIMESTAMP '2020-01-01' open_date, 'branch' open_channel,
                 'staff' sourced_by, 'ACTIVE' status, 'A' status_code_raw,
                 NULL::TIMESTAMP close_date, 'single' mode_of_operation, 'Y' has_nomination,
                 false minor_flag, true debit_card_flag, false cheque_book_flag, true upi_flag,
                 true mobile_banking_flag, false internet_banking_flag, true sms_alert_flag,
                 0.0 od_limit, 0.0 lien_amount, '2025-09-30' snapshot_date
          FROM txn GROUP BY account_id
        ) TO '{p("customers/accounts_snapshot.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (
          SELECT 'CUST_' || account_id AS customer_id, any_value(bank_id) bank_id, 'C' native_cif_no,
                 'Name' full_name, TIMESTAMP '1960-05-05' dob, 'M' gender, 'pensioner' occupation,
                 120000.0 declared_annual_income, 'low' income_band, '575001' pin,
                 'Dakshina Kannada' district, 'Karnataka' state, 'rural' rural_urban,
                 'kn' preferred_language, 'full' kyc_flags, 'low' kyc_risk_rating,
                 'individual' customer_type, true pan_available, 'h' pan_hash, true aadhaar_seeded,
                 'h' aadhaar_hash, false email_available, 'h' mobile_hash, 't' address_token,
                 'BR1' home_branch_id, TIMESTAMP '2020-01-01' relationship_start_date,
                 TIMESTAMP '2023-01-01' kyc_last_updated
          FROM txn GROUP BY account_id
        ) TO '{p("customers/customers.parquet")}' (FORMAT PARQUET)
    """)

    # ---------------------------------------------------------- devices
    con.execute(f"""
        COPY (
          SELECT 'S_' || txn_id AS session_id, bank_id, 'CUST_' || account_id customer_id,
                 account_id, 'DEV_' || account_id AS device_id, 'android' os_string,
                 'm' device_model, '1.0' app_version,
                 txn_ts - INTERVAL 2 MINUTE AS start_ts, txn_ts + INTERVAL 1 MINUTE AS end_ts,
                 '10.0.0.1' ip_address, 12.9 geo_lat, 74.8 geo_lon,
                 CASE WHEN txn_id = 'K4' THEN 'OTP' ELSE 'MPIN' END auth_method,
                 (txn_id = 'K4') AS active_call_flag, false AS screen_share_flag,
                 (txn_id = 'K4') AS new_payee_added, 12::BIGINT events_count
          FROM txn WHERE bank_id <> 'BNK_DCB' AND dc = 'D' AND hash(txn_id) % 4 = 0
             OR txn_id = 'K4'
        ) TO '{p("devices/sessions/part-0.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT session_id, substr(session_id, 3) AS txn_id
              FROM read_parquet('{p("devices/sessions/part-0.parquet")}'))
        TO '{p("devices/session_txn/part-0.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
                ('CUST_ACC_KNOWN','ACC_KNOWN','DEV_OLD',TIMESTAMP '2023-01-01','first_install'),
                ('CUST_ACC_KNOWN','ACC_KNOWN','DEV_ACC_KNOWN',TIMESTAMP '2025-01-11 20:00:00',
                 'new_device')) t(customer_id, account_id, device_id, bind_ts, bind_reason))
        TO '{p("devices/bindings/part-0.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT 'CUST_ACC_KNOWN' customer_id, TIMESTAMP '2025-01-11 18:00:00' change_ts,
                     'branch' channel, 'newhash' new_mobile_hash)
        TO '{p("devices/mobile_number_changes.parquet")}' (FORMAT PARQUET)
    """)

    # ---------------------------------------------------------- payees
    con.execute(f"""
        COPY (
          SELECT 'PR_' || cp_identifier || '_' || bank_id AS payee_ref, bank_id,
                 CASE WHEN cp_identifier LIKE '**%@%' THEN 'person' || substr(cp_identifier, 3)
                      WHEN any_value(cp_type) = 'merchant'
                          THEN lower(replace(cp_identifier, ' ', '')) || '.1@okb'
                      ELSE '' END AS payee_identifier,
                 any_value(cp_type) AS payee_type,
                 CASE WHEN cp_identifier = '**ewguy@pst' THEN TIMESTAMP '2025-01-10'
                      ELSE TIMESTAMP '2023-06-01' END AS vpa_created_date,
                 min(txn_ts) AS first_seen_ts
          FROM txn WHERE cp_identifier <> '' GROUP BY bank_id, cp_identifier
        ) TO '{p("payees/payee_registry.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (
          SELECT 'PR_' || cp_identifier || '_' || bank_id AS payee_ref,
                 CAST(txn_ts AS DATE) AS date, count(DISTINCT account_id) AS distinct_payers
          FROM txn WHERE dc = 'D' GROUP BY 1, 2
        ) TO '{p("payees/payee_daily_payers-0.parquet")}' (FORMAT PARQUET)
    """)
    os.makedirs(p("network/BNK_SAH"), exist_ok=True)
    con.execute(f"""
        COPY (
          SELECT account_id, 'PR_' || cp_identifier || '_' || bank_id AS payee_ref,
                 date_diff('month', DATE '2024-04-01', CAST(txn_ts AS DATE)) + 1 AS month,
                 count(*) AS n_txn, sum(amount) AS amount
          FROM txn WHERE dc = 'D' AND status_std = 'SUCCESS' AND NOT is_system_entry
            AND bank_id = 'BNK_SAH' AND cp_identifier <> ''
          GROUP BY 1, 2, 3
        ) TO '{p("network/BNK_SAH/part-0.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT 'ACC_X' account_id, 'personewguy@pst' vpa, TIMESTAMP '2025-01-11' listed_ts,
                     'complaint' source)
        TO '{p("payees/negative_registry.parquet")}' (FORMAT PARQUET)
    """)
    # ---------------------------------------------------------- S5 scam artefacts
    # K4 (2025-01-12 09:00) follows a call from a High-risk number at 08:50 that lasts
    # 15 min (still going on), and an SMS link at 08:30. The 09:00:00 call (same second)
    # and the 09:30 call come too late and must not count.
    s5 = os.path.join(root, "S5_scam_artefacts")
    os.makedirs(s5, exist_ok=True)
    con.execute(f"""
        COPY (
          SELECT * FROM (VALUES
            ('CL1', 'CUST_ACC_KNOWN', '+91900000BAD', TIMESTAMP '2025-01-12 08:50:00', 900, 'K4'),
            ('CL2', 'CUST_ACC_KNOWN', '+91900000BAD', TIMESTAMP '2025-01-12 09:00:00', 60, NULL),
            ('CL3', 'CUST_ACC_KNOWN', '+91900000NEW', TIMESTAMP '2025-01-12 09:30:00', 60, NULL),
            ('CL4', 'CUST_ACC_KNOWN', '+91900000MOM', TIMESTAMP '2024-12-01 10:00:00', 120, NULL))
            t(call_id, customer_id, caller_number, call_ts, duration_sec, linked_txn_id)
          UNION ALL
          SELECT 'CR' || txn_id, 'CUST_' || account_id, '+9190000' || (hash(account_id) % 50),
                 txn_ts - INTERVAL 20 MINUTE, 200, NULL
          FROM txn WHERE dc = 'D' AND hash(txn_id) % 40 = 0 AND account_id <> 'ACC_KNOWN'
        ) TO '{os.path.join(s5, "calls.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
            ('M1', 'CUST_ACC_KNOWN', 'VK-KYCUPD', TIMESTAMP '2025-01-12 08:30:00', true),
            ('M2', 'CUST_ACC_KNOWN', 'AD-BANK', TIMESTAMP '2024-11-01 08:30:00', false))
            t(msg_id, customer_id, sender_id, sent_ts, has_link))
        TO '{os.path.join(s5, "sms_messages.parquet")}' (FORMAT PARQUET)
    """)
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
                ('+91900000BAD', 'High', TIMESTAMP '2025-01-01 00:00:00'),
                ('+91900000MOM', 'Low', NULL),
                -- flagged only after its SMS: must NOT make that SMS risky
                ('VK-KYCUPD', 'Very High', TIMESTAMP '2025-01-12 09:30:00'))
                t(phone_number, fri_tier, fri_flagged_ts))
        TO '{os.path.join(s5, "phone_numbers.parquet")}' (FORMAT PARQUET)
    """)
    con.close()

    return root


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "mock_d5"
    make_mock(out)
    print(f"Mock dataset written to {out}")
