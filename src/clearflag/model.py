"""
Stage 4 and 5: a simple rules baseline, then a LightGBM model.

Plain-language version:
- Each payment has ~50 clues (features). The model looks at past payments where we
  know the answer (fraud or not) and learns how much each clue matters, alone and
  in combination. It outputs a risk score; higher = more likely fraud.
- We judge it the way the leaderboard does: "average precision" (AP). It rewards
  putting real frauds at the very TOP of the ranked list. A random guess scores
  about 0.0003 here because fraud is so rare.
- We also report something easier to explain: "if the bank checks the riskiest
  0.1% / 0.5% / 1% of payments, what share of all frauds does it catch?"
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config

# Columns that are ids, labels or helpers, never clues for the model.
NOT_FEATURES = {
    "txn_id", "account_id", "ts", "period", "is_fraud", "report_date",
    "label_complaint", "complaint_category", "payee_ref", "sample_weight",
    "balance_before",  # same information as share_of_balance, but in rupees
    # counts every tap in the app session, including taps AFTER the payment;
    # a live system would not know those yet, so it is a small leak of the future
    "sess_events_count",
}

# App-session clues. Two of the five banks (incl. the co-op bank) have no app data;
# we train a second model without these to show what those banks are missing.
SESSION_FEATURES = {
    "has_session", "sess_active_call", "sess_screen_share", "sess_new_payee_added",
    "sess_auth_method", "sess_otp_login", "sess_events_count", "sess_new_device",
    "sess_n_prev_24h", "sess_secs_to_payment",
}

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "metric": "average_precision",
    "verbose": -1,
    "seed": 42,
}


# ------------------------------------------------------------------ data
def load(path):
    df = pd.read_parquet(path)
    df["ts"] = pd.to_datetime(df["ts"])
    if "sample_weight" in df:
        df["sample_weight"] = df["sample_weight"].astype(float)
    df["is_fraud"] = df["is_fraud"].astype(int)
    return df


def feature_columns(df, drop_session=False, drop_s5=False):
    cols = [c for c in df.columns if c not in NOT_FEATURES]
    if drop_session:
        cols = [c for c in cols if c not in SESSION_FEATURES]
    if drop_s5:
        cols = [c for c in cols if not is_s5(c)]
    return cols


def is_s5(col):
    """S5 scam-call / SMS clues (added by scripts/08_s5_features.py)."""
    return col.startswith("s5_")


def make_categories(df, cols):
    """Text columns become categories with a fixed list taken from training data,
    so new data is encoded the same way."""
    cats = {}
    for c in cols:
        d = df[c].dtype
        is_number = pd.api.types.is_numeric_dtype(d) or pd.api.types.is_bool_dtype(d)
        if not is_number and not _looks_numeric(df[c]):
            cats[c] = sorted(df[c].dropna().astype(str).unique().tolist())
    return cats


def _looks_numeric(s):
    """True for columns of Python numbers (e.g. Decimal) that pandas stores as objects."""
    sample = s.dropna().head(1000)
    return len(sample) > 0 and pd.to_numeric(sample, errors="coerce").notna().all()


def encode(df, cols, cats):
    x = df[cols].copy()
    for c in cols:
        if c in cats:
            x[c] = pd.Categorical(x[c].astype("string"), categories=cats[c])
        else:
            x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
    return x


def split(df):
    """Time split (never shuffle): learn on older payments, test on newer ones.
    Jul-Sep 2025 are left out of testing: many frauds there were not reported yet."""
    fit = df[df["ts"] <= pd.Timestamp(config.FIT_END)]
    valid = df[(df["ts"] >= pd.Timestamp(config.VALID_START))
               & (df["ts"] <= pd.Timestamp(config.VALID_END))]
    return fit, valid


# ------------------------------------------------------------------ scoring
def ap(y, score, w):
    return float(average_precision_score(y, score, sample_weight=w))


def catch_rates(y, score, w, budgets=(0.001, 0.005, 0.01, 0.05)):
    """Share of frauds caught if the bank checks the top X% riskiest payments."""
    order = np.argsort(-np.asarray(score), kind="stable")
    y, w = np.asarray(y)[order], np.asarray(w)[order]
    cum_w = np.cumsum(w) / w.sum()
    total_fraud = y.sum()
    out = {}
    for b in budgets:
        k = np.searchsorted(cum_w, b, side="right")
        out[b] = float(y[:k].sum() / total_fraud) if total_fraud else float("nan")
    return out


def rules_score(df):
    """Stage 4 baseline: count red flags, no learning. The model must beat this."""
    def flag(cond):
        return cond.fillna(False).astype(int)

    s = (
        3 * flag(df["sess_screen_share"] == 1)
        + 3 * flag(df["sess_new_device"] == 1)
        + 2 * flag(df["sess_active_call"] == 1)
        + 2 * flag(df["sess_new_payee_added"] == 1)
        + 2 * flag(df["sess_otp_login"] == 1)
        + 2 * flag(df.get("payee_on_negative_list", pd.Series(0, index=df.index)) == 1)
        + 2 * flag(df["drains_balance"] == 1)
        + 2 * flag(df["payee_n_prior"] <= 7)
        + 1 * flag(df["n_to_payee_24h"] >= 1)
        + 1 * flag(df["is_night"] == 1)
        + 1 * flag(df["first_time_payee"] == 1)
        + 1 * flag(df["amount"] >= 1500)
        + 1 * flag(df["channel_std"].isin(["IMPS", "RTGS"]))
    )
    # money to shops, cash and banks never carried fraud
    s = s.where(df["cp_type"] == "individual", -1)
    return s.astype(float)


# ------------------------------------------------------------------ model
def train(fit, valid, cols, cats, rounds=3000, early_stop=100, params=None):
    import lightgbm as lgb

    p = dict(LGB_PARAMS, **(params or {}))
    dfit = lgb.Dataset(encode(fit, cols, cats), fit["is_fraud"], free_raw_data=False)
    dval = lgb.Dataset(encode(valid, cols, cats), valid["is_fraud"],
                       weight=valid["sample_weight"], reference=dfit, free_raw_data=False)
    booster = lgb.train(
        p, dfit, num_boost_round=rounds, valid_sets=[dval], valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stop, verbose=False), lgb.log_evaluation(0)],
    )
    return booster


def train_final(df, cols, cats, n_rounds, params=None):
    """Retrain on ALL labelled months with the number of rounds found on validation."""
    import lightgbm as lgb

    p = dict(LGB_PARAMS, **(params or {}))
    d = lgb.Dataset(encode(df, cols, cats), df["is_fraud"])
    return lgb.train(p, d, num_boost_round=max(int(n_rounds * 1.1), 50))


def importance(booster, top=25):
    gain = booster.feature_importance(importance_type="gain")
    names = booster.feature_name()
    total = gain.sum() or 1.0
    pairs = sorted(zip(names, gain), key=lambda t: -t[1])[:top]
    return [(n, round(100 * g / total, 1)) for n, g in pairs]
