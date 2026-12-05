"""
Stage 6: turn a model score into something a customer and a bank officer understand.

1. Risk score 0-100 and an action
   The model's raw output is only meaningful as a ranking, so we place each payment
   on the ranking of all payments and map it to ClearFlag's bands:
       riskiest 0.1%  -> HOLD    (75-100)  bank reviews before the money moves
       next 0.9%      -> VERIFY  (40-74)   customer sees a warning + extra check
       other 99%      -> ALLOW   (0-39)    nothing changes
   On the test months, the riskiest 0.1% held 76% of frauds and the top 1% held 94%.

2. Top-3 reasons
   LightGBM can tell, for one payment, how much each clue pushed its score up or down
   (a "contribution", the same idea as SHAP values). We add up the contributions of
   related clues (e.g. everything about the receiver), keep only reasons whose fact
   is actually true for this payment, and show the three biggest as short sentences.

Kannada texts were written by us and need a check by a native speaker.
"""

import json

import numpy as np
import pandas as pd

HOLD_SHARE = 0.001    # riskiest 0.1% of payments
VERIFY_SHARE = 0.01   # riskiest 1% (hold + verify)


# ------------------------------------------------------------------ helpers
def _num(row, col, default=np.nan):
    v = row.get(col, default)
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def rupees(x):
    """Indian-style grouping: 1234567 -> 12,34,567."""
    n = int(round(x))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return ("-" if n < 0 else "") + "₹" + s


def _ago(x):
    """'today', '1 day ago', '12 days ago'."""
    d = int(round(x))
    return "today" if d <= 0 else ("1 day ago" if d == 1 else f"{d} days ago")


def _ago_kn(x):
    """'ಇಂದು', '1 ದಿನದ ಹಿಂದೆ', '12 ದಿನಗಳ ಹಿಂದೆ'."""
    d = int(round(x))
    return "ಇಂದು" if d <= 0 else ("1 ದಿನದ ಹಿಂದೆ" if d == 1 else f"{d} ದಿನಗಳ ಹಿಂದೆ")


def _mins(x):
    """'just now', '1 minute ago', '12 minutes ago'."""
    m = int(round(x))
    return "just now" if m < 1 else ("1 minute ago" if m == 1 else f"{m} minutes ago")


def _mins_kn(x):
    m = int(round(x))
    return "ಈಗಷ್ಟೇ" if m < 1 else ("1 ನಿಮಿಷದ ಹಿಂದೆ" if m == 1 else f"{m} ನಿಮಿಷಗಳ ಹಿಂದೆ")


# ------------------------------------------------------------------ reasons
# code: (clues that feed it, when it is true, English text, Kannada text)
REASONS = {
    "SCREEN_SHARE": (
        ["sess_screen_share"],
        lambda r: _num(r, "sess_screen_share") == 1,
        lambda r: "Your screen is being shared with someone right now",
        lambda r: "ನಿಮ್ಮ ಪರದೆಯನ್ನು ಈಗ ಬೇರೆಯವರೊಂದಿಗೆ ಹಂಚಿಕೊಳ್ಳಲಾಗುತ್ತಿದೆ",
    ),
    "ON_CALL": (
        ["sess_active_call", "s5_call_ongoing"],
        lambda r: _num(r, "sess_active_call") == 1 or _num(r, "s5_call_ongoing") == 1,
        lambda r: "You are on a phone call. Banks never ask you to pay during a call",
        lambda r: "ನೀವು ಫೋನ್ ಕರೆಯಲ್ಲಿದ್ದೀರಿ. ಬ್ಯಾಂಕ್ ಎಂದಿಗೂ ಕರೆಯ ವೇಳೆ ಹಣ ಕಳುಹಿಸಲು ಹೇಳುವುದಿಲ್ಲ",
    ),
    # S5 phone records (scripts/08_s5_features.py)
    "RISKY_CALL": (
        ["s5_risky_call_30m", "s5_mins_since_risky_call", "s5_risky_calls_24h"],
        lambda r: _num(r, "s5_risky_call_30m") == 1,
        lambda r: f"A number flagged for fraud called you {_mins(_num(r, 's5_mins_since_risky_call'))}",
        lambda r: f"ವಂಚನೆಗಾಗಿ ಗುರುತಿಸಲಾದ ಸಂಖ್ಯೆಯಿಂದ {_mins_kn(_num(r, 's5_mins_since_risky_call'))} ನಿಮಗೆ ಕರೆ ಬಂದಿದೆ",
    ),
    "UNKNOWN_CALLER": (
        ["s5_new_caller_30m", "s5_mins_since_new_caller", "s5_mins_since_call",
         "s5_calls_24h", "s5_last_call_secs"],
        lambda r: _num(r, "s5_new_caller_30m") == 1,
        lambda r: (f"An unknown number called you {_mins(_num(r, 's5_mins_since_new_caller'))}. "
                   "Scammers often call just before asking for money"),
        lambda r: (f"{_mins_kn(_num(r, 's5_mins_since_new_caller'))} ಅಪರಿಚಿತ ಸಂಖ್ಯೆಯಿಂದ ಕರೆ ಬಂದಿದೆ. "
                   "ವಂಚಕರು ಹಣ ಕೇಳುವ ಮೊದಲು ಹೆಚ್ಚಾಗಿ ಕರೆ ಮಾಡುತ್ತಾರೆ"),
    ),
    "SMS_LINK": (
        ["s5_sms_link_60m", "s5_mins_since_sms_link", "s5_sms_links_24h", "s5_sms_24h",
         "s5_risky_sms_24h"],
        lambda r: _num(r, "s5_sms_link_60m") == 1,
        lambda r: (f"You got an SMS with a link {_mins(_num(r, 's5_mins_since_sms_link'))}. "
                   "Banks never ask you to pay through an SMS link"),
        lambda r: (f"{_mins_kn(_num(r, 's5_mins_since_sms_link'))} ಲಿಂಕ್ ಇರುವ SMS ಬಂದಿದೆ. "
                   "ಬ್ಯಾಂಕ್ ಎಂದಿಗೂ SMS ಲಿಂಕ್ ಮೂಲಕ ಹಣ ಕಳುಹಿಸಲು ಹೇಳುವುದಿಲ್ಲ"),
    ),
    "NEW_DEVICE": (
        ["sess_new_device", "days_since_device_bind", "last_bind_reason",
         "n_device_binds_prior"],
        lambda r: _num(r, "sess_new_device") == 1 or _num(r, "days_since_device_bind", 999) <= 30,
        lambda r: ("This is the first payment from this phone"
                   if _num(r, "sess_new_device") == 1
                   else f"Your app was moved to a new phone {_ago(_num(r, 'days_since_device_bind'))}"),
        lambda r: ("ಈ ಫೋನ್‌ನಿಂದ ಇದು ಮೊದಲ ಪಾವತಿ"
                   if _num(r, "sess_new_device") == 1
                   else f"ನಿಮ್ಮ ಆ್ಯಪ್ ಅನ್ನು {_ago_kn(_num(r, 'days_since_device_bind'))} ಹೊಸ ಫೋನ್‌ಗೆ ಬದಲಾಯಿಸಲಾಗಿದೆ"),
    ),
    "OTP_LOGIN": (
        ["sess_otp_login", "sess_auth_method"],
        lambda r: _num(r, "sess_otp_login") == 1,
        lambda r: "You logged in with an OTP instead of your usual PIN or fingerprint",
        lambda r: "ನೀವು ಸಾಮಾನ್ಯ PIN/ಬೆರಳಚ್ಚಿನ ಬದಲು OTP ಮೂಲಕ ಲಾಗಿನ್ ಆಗಿದ್ದೀರಿ",
    ),
    "NEW_PAYEE_IN_SESSION": (
        ["sess_new_payee_added"],
        lambda r: _num(r, "sess_new_payee_added") == 1,
        lambda r: "A new payee was added just before this payment",
        lambda r: "ಈ ಪಾವತಿಗೆ ಸ್ವಲ್ಪ ಮುಂಚೆ ಹೊಸ ಪಾವತಿದಾರರನ್ನು ಸೇರಿಸಲಾಗಿದೆ",
    ),
    "NEW_PAYEE": (
        ["first_time_payee", "n_prior_to_payee", "days_since_first_to_payee",
         "acct_new_payees_24h", "acct_new_payees_7d"],
        lambda r: _num(r, "first_time_payee") == 1 or _num(r, "days_since_first_to_payee", 999) <= 90,
        lambda r: ("You have never paid this person before"
                   if _num(r, "first_time_payee") == 1
                   else ("You started paying this person only today" if _num(r, 'days_since_first_to_payee') < 0.5
                         else f"You started paying this person only {_ago(_num(r, 'days_since_first_to_payee'))}")),
        lambda r: ("ನೀವು ಈ ವ್ಯಕ್ತಿಗೆ ಹಿಂದೆಂದೂ ಹಣ ಕಳುಹಿಸಿಲ್ಲ"
                   if _num(r, "first_time_payee") == 1
                   else ("ನೀವು ಈ ವ್ಯಕ್ತಿಗೆ ಇಂದೇ ಹಣ ಕಳುಹಿಸಲು ಆರಂಭಿಸಿದ್ದೀರಿ" if _num(r, 'days_since_first_to_payee') < 0.5
                         else f"ನೀವು ಈ ವ್ಯಕ್ತಿಗೆ ಕೇವಲ {_ago_kn(_num(r, 'days_since_first_to_payee'))} ಹಣ ಕಳುಹಿಸಲು ಆರಂಭಿಸಿದ್ದೀರಿ")),
    ),
    "FRESH_RECEIVER": (
        ["payee_n_prior", "payee_n_7d", "payee_new_payers_7d", "payee_new_payers_24h",
         "payee_bank_age_days", "payee_daily_payers_7d", "payee_daily_payers_prev_day",
         "payee_link_method", "payee_type", "cp_type"],
        lambda r: _num(r, "payee_n_prior", 999) <= 7,
        lambda r: "Almost nobody at your bank has paid this receiver before",
        lambda r: "ನಿಮ್ಮ ಬ್ಯಾಂಕ್‌ನಲ್ಲಿ ಈ ಸ್ವೀಕರಿಸುವವರಿಗೆ ಹಿಂದೆ ಯಾರೂ ಹೆಚ್ಚಾಗಿ ಹಣ ಕಳುಹಿಸಿಲ್ಲ",
    ),
    "YOUNG_UPI_ID": (
        ["payee_vpa_age_days"],
        lambda r: _num(r, "payee_vpa_age_days", 99999) <= 180,
        lambda r: f"The receiver's UPI ID was created only {_ago(_num(r, 'payee_vpa_age_days'))}",
        lambda r: f"ಸ್ವೀಕರಿಸುವವರ UPI ID ಕೇವಲ {_ago_kn(_num(r, 'payee_vpa_age_days'))} ರಚಿಸಲಾಗಿದೆ",
    ),
    "REPORTED_RECEIVER": (
        ["payee_on_negative_list"],
        lambda r: _num(r, "payee_on_negative_list") == 1,
        lambda r: "This receiver has been reported for fraud",
        lambda r: "ಈ ಸ್ವೀಕರಿಸುವವರ ವಿರುದ್ಧ ವಂಚನೆ ದೂರು ದಾಖಲಾಗಿದೆ",
    ),
    "BIG_AMOUNT": (
        ["amount", "log_amount", "amt_vs_avg_90d", "amt_vs_max_90d", "acct_avg_amt_90d",
         "acct_max_amt_90d"],
        lambda r: _num(r, "amt_vs_avg_90d", 0) >= 3,
        lambda r: f"{rupees(_num(r, 'amount'))} is {int(round(_num(r, 'amt_vs_avg_90d')))}x "
                  "more than you usually send",
        lambda r: f"{rupees(_num(r, 'amount'))} ನೀವು ಸಾಮಾನ್ಯವಾಗಿ ಕಳುಹಿಸುವುದಕ್ಕಿಂತ "
                  f"{int(round(_num(r, 'amt_vs_avg_90d')))} ಪಟ್ಟು ಹೆಚ್ಚು",
    ),
    "DRAINS_BALANCE": (
        ["share_of_balance", "drains_balance"],
        lambda r: _num(r, "share_of_balance", 0) >= 0.5,
        lambda r: f"This payment uses {min(100, int(round(100 * _num(r, 'share_of_balance'))))}% "
                  "of your balance",
        lambda r: f"ಈ ಪಾವತಿ ನಿಮ್ಮ ಬ್ಯಾಲೆನ್ಸ್‌ನ "
                  f"{min(100, int(round(100 * _num(r, 'share_of_balance'))))}% ಬಳಸುತ್ತದೆ",
    ),
    "REPEAT_PAYMENTS": (
        ["n_to_payee_24h", "sum_to_payee_24h", "sum_to_payee_7d", "acct_n_1h", "acct_sum_1h",
         "acct_n_24h", "acct_sum_24h", "acct_amt_to_young_payees_7d", "hours_since_prev_debit"],
        lambda r: _num(r, "n_to_payee_24h", 0) >= 1 or _num(r, "acct_n_1h", 0) >= 2,
        lambda r: (f"You already sent {rupees(_num(r, 'sum_to_payee_24h'))} to this person "
                   "in the last 24 hours"
                   if _num(r, "n_to_payee_24h", 0) >= 1
                   else f"{int(_num(r, 'acct_n_1h'))} payments from your account in the last hour"),
        lambda r: (f"ಕಳೆದ 24 ಗಂಟೆಗಳಲ್ಲಿ ನೀವು ಈ ವ್ಯಕ್ತಿಗೆ ಈಗಾಗಲೇ "
                   f"{rupees(_num(r, 'sum_to_payee_24h'))} ಕಳುಹಿಸಿದ್ದೀರಿ"
                   if _num(r, "n_to_payee_24h", 0) >= 1
                   else f"ಕಳೆದ ಒಂದು ಗಂಟೆಯಲ್ಲಿ ನಿಮ್ಮ ಖಾತೆಯಿಂದ {int(_num(r, 'acct_n_1h'))} ಪಾವತಿಗಳು"),
    ),
    "NIGHT": (
        ["is_night", "hour"],
        lambda r: _num(r, "is_night") == 1,
        lambda r: f"Payment at an unusual hour ({int(_num(r, 'hour')):02d}:00)",
        lambda r: f"ಅಸಾಮಾನ್ಯ ಸಮಯದಲ್ಲಿ ಪಾವತಿ ({int(_num(r, 'hour')):02d}:00)",
    ),
    "SIM_CHANGE": (
        ["days_since_mobile_change", "n_mobile_changes_prior"],
        lambda r: _num(r, "days_since_mobile_change", 999) <= 30,
        lambda r: f"Your registered mobile number changed {_ago(_num(r, 'days_since_mobile_change'))}",
        lambda r: f"ನಿಮ್ಮ ನೋಂದಾಯಿತ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ {_ago_kn(_num(r, 'days_since_mobile_change'))} ಬದಲಾಗಿದೆ",
    ),
    "FAST_TRANSFER": (
        ["channel_std"],
        lambda r: str(r.get("channel_std")) in ("IMPS", "RTGS") and _num(r, "amount", 0) >= 10000,
        lambda r: f"Large instant bank transfer ({r.get('channel_std')}) that is hard to reverse",
        lambda r: f"ಹಿಂಪಡೆಯಲು ಕಷ್ಟವಾದ ದೊಡ್ಡ ತಕ್ಷಣದ ಬ್ಯಾಂಕ್ ವರ್ಗಾವಣೆ ({r.get('channel_std')})",
    ),
}

FEATURE_TO_REASON = {f: code for code, (feats, *_rest) in REASONS.items() for f in feats}

# Signs that someone is controlling or coaching the customer right now. When true and
# pushing risk up, they are always shown first: they are what the customer can act on.
PRIORITY = ("SCREEN_SHARE", "ON_CALL", "RISKY_CALL", "UNKNOWN_CALLER", "SMS_LINK",
            "REPORTED_RECEIVER", "NEW_DEVICE", "OTP_LOGIN")


def reasons_for(row, contrib, feature_names, k=3):
    """Top-k reasons for one payment.
    row: dict of feature values; contrib: contributions aligned with feature_names."""
    totals = {}
    for name, c in zip(feature_names, contrib):
        code = FEATURE_TO_REASON.get(name)
        if code is not None:
            totals[code] = totals.get(code, 0.0) + float(c)
    out = []
    ranked = sorted(totals.items(), key=lambda t: (t[0] not in PRIORITY, -t[1]))
    for code, total in ranked:
        if total <= 0:
            continue
        _, is_true, en, kn = REASONS[code]
        try:
            if not is_true(row):
                continue
            out.append({"code": code, "text_en": en(row), "text_kn": kn(row),
                        "weight": round(total, 3)})
        except (TypeError, ValueError):
            continue
        if len(out) == k:
            break
    return out


# ------------------------------------------------------------------ score -> 0-100
def make_calibration(raw_scores, n_points=2001):
    """Remember where scores fall in the ranking of all payments (quantiles), and the
    thresholds for verify (top 1%) and hold (top 0.1%)."""
    raw = np.asarray(raw_scores, dtype=float)
    qs = np.linspace(0, 1, n_points)
    return {
        "quantiles": np.quantile(raw, qs).tolist(),
        "verify_threshold": float(np.quantile(raw, 1 - VERIFY_SHARE)),
        "hold_threshold": float(np.quantile(raw, 1 - HOLD_SHARE)),
        "n_payments": int(raw.size),
    }


def _rank(raw, cal):
    q = np.asarray(cal["quantiles"])
    pos = np.searchsorted(q, raw, side="right") - 1
    return np.clip(pos, 0, len(q) - 1) / (len(q) - 1)


def risk_and_action(raw, cal):
    """Map raw model output to (risk 0-100, action). Works for one value or an array."""
    raw = np.atleast_1d(np.asarray(raw, dtype=float))
    rank = _rank(raw, cal)
    hold = raw >= cal["hold_threshold"]
    verify = (raw >= cal["verify_threshold"]) & ~hold
    lo_v, lo_h = 1 - VERIFY_SHARE, 1 - HOLD_SHARE
    risk = np.where(
        hold, 75 + 25 * np.clip((rank - lo_h) / HOLD_SHARE, 0, 1),
        np.where(verify, 40 + 34 * np.clip((rank - lo_v) / (VERIFY_SHARE - HOLD_SHARE), 0, 1),
                 39 * np.clip(rank / lo_v, 0, 1)))
    action = np.where(hold, "hold", np.where(verify, "verify", "allow"))
    return np.round(risk).astype(int), action


def to_json(reasons):
    return json.dumps(reasons, ensure_ascii=False)


def row_dicts(df):
    """Rows as plain dicts with NaN -> None (so reason checks treat them as missing)."""
    return df.astype(object).where(pd.notna(df), None).to_dict("records")
