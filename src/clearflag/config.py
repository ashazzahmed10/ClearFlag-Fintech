"""Fixed settings shared by every script. Change values here, not inside scripts."""

# ------------------------------------------------------------------ periods
# Training labels are what the banks knew on 2025-09-30.
TRAIN_START = "2024-04-01"
TRAIN_END = "2025-09-30 23:59:59"
# Leaderboard scoring window (labels withheld).
EVAL_START = "2025-10-01"
EVAL_END = "2026-03-31 23:59:59"

# Validation split used for model selection. Report lag is long (p90 = 42 days),
# so Aug-Sep 2025 are under-labelled and are not used to judge the model.
FIT_END = "2025-03-31 23:59:59"
VALID_START = "2025-04-01"
VALID_END = "2025-06-30 23:59:59"

# ------------------------------------------------------------------ scope
# Only money-transfer debits carry fraud in the training labels
# (UPI 71%, IMPS 16%, RTGS 5%, OTHER 5%, NEFT 3%; zero in ATM, POS, cash, ...).
TRANSFER_CHANNELS = ("UPI", "IMPS", "NEFT", "RTGS", "OTHER")

# ------------------------------------------------------------------ tables
# Paths are relative to the D5 (or D1+D3) root folder. A path ending in
# ".parquet" may be a single file or a folder; anything else is a folder.
TABLES = {
    "txn": "transactions/harmonised",
    "fraud": "labels_train/fraud_transactions_reported.parquet",
    "complaints": "labels_train/complaints.parquet",
    "mule": "labels_train/mule_flags_*.parquet",
    "accounts": "customers/accounts_snapshot.parquet",
    "accounts_after": "customers/accounts_opened_after_snapshot.parquet",
    "customers": "customers/customers.parquet",
    "sessions": "devices/sessions",
    "session_txn": "devices/session_txn",
    "bindings": "devices/bindings",
    "mobile_changes": "devices/mobile_number_changes.parquet",
    "payees": "payees/payee_registry.parquet",
    "payee_daily": "payees/payee_daily_payers-*.parquet",
    "negative": "payees/negative_registry.parquet",
    "network": "network",
}
BANKS_CSV = "reference/banks.csv"

# ------------------------------------------------------------------ sampling
# Fraud is ~0.02% of debits. For training we keep every positive and a
# random share of negatives, with a weight so rates stay correct.
DEFAULT_NEG_RATE = 0.05
