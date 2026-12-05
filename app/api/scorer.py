"""
Scores a payment from the app.

Uses the real ClearFlag model (src/clearflag) when its files are found, otherwise a
simple points system so the app still runs without them.

Model files: put model.txt, model_meta.json, calibration.json, explained_payments.parquet
and (for the best live scores) demo_features.parquet in the repo's outputs/ folder,
or point CLEARFLAG_MODEL_DIR at the folder that has them.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

MODEL_DIR = Path(os.environ.get("CLEARFLAG_MODEL_DIR", REPO / "outputs"))

_scorer = None
MODE = "fallback"
SCORED = []   # preview switches the loaded model actually scores
try:
    if (MODEL_DIR / "model.txt").exists():
        from clearflag.api import Scorer, apply_changes

        _scorer = Scorer(MODEL_DIR)
        MODE = "model"
        SCORED = _scorer.scored_signals()
        print(f"ClearFlag: real model loaded from {MODEL_DIR}")
    else:
        print(f"ClearFlag: no model.txt in {MODEL_DIR}, using the simple points scorer")
except Exception as e:  # keep the demo running even if the model can't load
    print(f"ClearFlag: could not load the model ({e}), using the simple points scorer")


def _model_score(payment):
    features = {}
    if payment.at_night:
        features.update(is_night=1, hour=2)
    req = SimpleNamespace(
        amount=payment.amount, on_call=payment.on_call, screen_share=payment.screen_sharing,
        new_device=payment.new_device, otp_login=payment.otp_login,
        new_payee_added=payment.new_payee_in_session,
        first_time_payee=payment.first_time_payee,
        # S5 switches only change the score when the model was trained with S5 clues
        unknown_caller=payment.unknown_caller and "unknown_caller" in SCORED,
        sms_link=payment.sms_link and "sms_link" in SCORED, features=features)
    base, _ = _scorer.base_row()
    out = _scorer.score_row(apply_changes(base, req), "en")
    reasons = [{"code": r["code"], "text_en": r["text_en"], "text_kn": r["text_kn"]}
               for r in out["reasons"]]
    return out["risk"], out["action"], reasons


def _points_score(payment):
    signals = [(payment.screen_sharing, 45, 'screen_share'), (payment.on_call, 30, 'on_call'),
               (payment.new_device, 25, 'new_device'), (payment.new_payee_in_session, 20, 'new_payee'),
               (payment.otp_login, 15, 'otp_login'), (payment.first_time_payee, 10, 'first_payee'),
               (payment.amount > 20000, 10, 'large_amount')]
    active = sorted([(points, reason) for enabled, points, reason in signals if enabled], reverse=True)
    score = min(100, sum(points for points, _ in active))
    return score, 'hold' if score >= 70 else 'verify' if score >= 30 else 'allow', [reason for _, reason in active[:3]]


def score_payment(payment):
    """Returns (risk 0-100, 'allow' | 'verify' | 'hold', up to three reasons)."""
    if _scorer is not None:
        return _model_score(payment)
    return _points_score(payment)
