"""Checks for risk bands and reason sentences (no data needed)."""

import subprocess
import sys

import numpy as np

from clearflag import explain


def test_rupees_indian_grouping():
    assert explain.rupees(500) == "₹500"
    assert explain.rupees(40000) == "₹40,000"
    assert explain.rupees(1234567) == "₹12,34,567"


def test_bands_cover_the_right_shares():
    raw = np.random.default_rng(0).random(100_000)
    cal = explain.make_calibration(raw)
    risk, action = explain.risk_and_action(raw, cal)
    share = {a: (action == a).mean() for a in ("allow", "verify", "hold")}
    assert abs(share["hold"] - 0.001) < 0.0005
    assert abs(share["verify"] - 0.009) < 0.002
    assert risk[action == "allow"].max() <= 39
    assert 40 <= risk[action == "verify"].min() and risk[action == "verify"].max() <= 74
    assert risk[action == "hold"].min() >= 75 and risk.max() <= 100
    order = np.argsort(raw)
    assert np.all(np.diff(risk[order]) >= 0)  # riskier raw score never gets a lower risk


def test_reasons_follow_contributions_and_facts():
    names = ["sess_active_call", "sess_screen_share", "payee_n_prior", "amount",
             "amt_vs_avg_90d", "customer_age", "is_night", "hour"]
    row = {"sess_active_call": 1, "sess_screen_share": 0, "payee_n_prior": 2,
           "amount": 40000, "amt_vs_avg_90d": 12.4, "customer_age": 67,
           "is_night": 0, "hour": 14}
    contrib = [2.0, 3.0, 1.5, 0.4, 0.9, 5.0, 0.8, 0.1]
    out = explain.reasons_for(row, contrib, names)
    codes = [r["code"] for r in out]
    # screen share has the biggest push but is not true for this payment -> skipped
    # customer age is a profile clue -> never shown to the customer
    # night is false -> skipped; on a call is a priority reason -> shown first
    assert codes == ["ON_CALL", "FRESH_RECEIVER", "BIG_AMOUNT"]
    assert out[2]["text_en"] == "₹40,000 is 12x more than you usually send"
    assert all(r["text_kn"] for r in out)


def test_negative_pushes_are_not_reasons():
    out = explain.reasons_for({"sess_active_call": 1}, [-1.0], ["sess_active_call"])
    assert out == []


def test_missing_values_do_not_crash():
    names = ["days_since_device_bind", "sess_new_device", "payee_vpa_age_days"]
    out = explain.reasons_for({"days_since_device_bind": None, "sess_new_device": None,
                               "payee_vpa_age_days": 3.2}, [1.0, 1.0, 1.0], names)
    assert [r["code"] for r in out] == ["YOUNG_UPI_ID"]
    assert out[0]["text_en"] == "The receiver's UPI ID was created only 3 days ago"


def test_explain_script_runs(tmp_path):
    from pathlib import Path

    from test_pipeline import REPO

    from mock_data import make_mock

    data = make_mock(str(tmp_path / "d5"))
    out = tmp_path / "out"
    for script, extra in [("02_build_features.py", ["--data", data]),
                          ("04_train_model.py", ["--features", str(out), "--max-rounds", "50"]),
                          ("05_explain.py", ["--features", str(out), "--model", str(out)])]:
        res = subprocess.run([sys.executable, str(Path(REPO) / "scripts" / script), *extra,
                              "--out", str(out)], capture_output=True, text=True)
        assert res.returncode == 0, script + res.stdout[-2000:] + res.stderr[-2000:]
    for name in ["calibration.json", "explained_payments.parquet", "explain_log.txt"]:
        assert (out / name).exists(), name


def test_priority_reason_comes_first_even_with_smaller_push():
    names = ["payee_n_prior", "sess_active_call"]
    out = explain.reasons_for({"payee_n_prior": 1, "sess_active_call": 1}, [3.0, 0.2], names)
    assert [r["code"] for r in out] == ["ON_CALL", "FRESH_RECEIVER"]


def test_day_wording():
    names = ["days_since_first_to_payee", "first_time_payee"]
    out = explain.reasons_for({"days_since_first_to_payee": 0.1, "first_time_payee": 0},
                              [1.0, 0.0], names)
    assert out[0]["text_en"] == "You started paying this person only today"
    assert "ಇಂದೇ" in out[0]["text_kn"]
    out = explain.reasons_for({"days_since_first_to_payee": 12, "first_time_payee": 0},
                              [1.0, 0.0], names)
    assert out[0]["text_en"] == "You started paying this person only 12 days ago"
    assert "ago ago" not in out[0]["text_en"]


def test_s5_phone_reasons_come_first_in_both_languages():
    names = ["s5_new_caller_30m", "s5_mins_since_new_caller", "s5_sms_link_60m",
             "payee_n_prior"]
    row = {"s5_new_caller_30m": 1, "s5_mins_since_new_caller": 4.0, "s5_sms_link_60m": 1,
           "s5_mins_since_sms_link": 12.0, "payee_n_prior": 2}
    out = explain.reasons_for(row, [0.5, 0.5, 0.3, 2.0], names)
    assert [r["code"] for r in out] == ["UNKNOWN_CALLER", "SMS_LINK", "FRESH_RECEIVER"]
    assert "4 minutes ago" in out[0]["text_en"] and "4 ನಿಮಿಷಗಳ ಹಿಂದೆ" in out[0]["text_kn"]
    assert "12 minutes ago" in out[1]["text_en"]
