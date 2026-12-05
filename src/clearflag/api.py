"""
Stage 8: the ClearFlag API. One small web server that the phone app and the bank
dashboard both talk to.

It loads the files that step 6 wrote on Kaggle (put them all in one folder):
    model.txt                    the trained model
    model_meta.json              its list of clues and text categories
    calibration.json             where HOLD / VERIFY / ALLOW start
    explained_payments.parquet   scored payments with top-3 reasons (bank dashboard)
    demo_features.parquet        optional: every clue for a few thousand of those
                                 payments, so the app can change one thing
                                 ("now I'm on a call") and get a live new score
    banks.json                   optional: bank_id -> bank name

Endpoints (all JSON; open /docs in a browser for a clickable list):
    GET  /api/health                  is the model loaded?
    POST /api/score                   score a payment live (phone app)
    GET  /api/payments                HOLD / VERIFY queue, filterable (bank dashboard)
    GET  /api/payments/{txn_id}       one stored payment with its reasons
    GET  /api/summary                 counts per action and bank, most common reasons
    GET  /api/examples                a few ready-made demo payments
    GET  /                            a simple built-in demo page
"""

import json
import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from . import explain, model

STATIC = Path(__file__).resolve().parent / "static"
LANGS = ("en", "kn")


# ------------------------------------------------------------------ helpers
def _clean(v):
    """Make one value JSON-safe: NaN -> None, numpy -> python, time -> text."""
    if v is None:
        return None
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(v))
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, (int, float, str, bool)):
        return v
    return str(v)


def pick_lang(lang, preferred=None):
    """'en' / 'kn' from the request, else from the customer's preferred language."""
    if lang in LANGS:
        return lang
    p = str(preferred or "").strip().lower()
    return "kn" if p.startswith("kn") or p.startswith("kan") else "en"


def with_text(reasons, lang):
    """Add a 'text' field in the chosen language next to text_en / text_kn."""
    return [dict(r, text=r.get(f"text_{lang}") or r.get("text_en")) for r in reasons]


# ------------------------------------------------------------------ the scorer
class Scorer:
    """Everything the API needs, loaded once from the model folder."""

    def __init__(self, folder):
        import lightgbm as lgb

        folder = Path(folder)
        self.folder = folder
        self.booster = lgb.Booster(model_file=str(folder / "model.txt"))
        meta = json.loads((folder / "model_meta.json").read_text())
        self.cols, self.cats = meta["features"], meta["categories"]
        self.cal = json.loads((folder / "calibration.json").read_text())

        self.banks = {}
        if (folder / "banks.json").exists():
            self.banks = json.loads((folder / "banks.json").read_text())

        self.payments = pd.DataFrame()
        p = folder / "explained_payments.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["txn_id"] = df["txn_id"].astype(str)
            df["reasons"] = [json.loads(r) if isinstance(r, str) else [] for r in df["reasons"]]
            df = df.drop_duplicates("txn_id")
            self.payments = df.sort_values("risk", ascending=False, kind="stable")
            self.payments = self.payments.set_index("txn_id", drop=False)

        self.demo = pd.DataFrame()
        p = folder / "demo_features.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["txn_id"] = df["txn_id"].astype(str)
            self.demo = df.drop_duplicates("txn_id").set_index("txn_id", drop=False)
        self.default_base = self._pick_default_base()

    # ---------------------------------------------------------- base payments
    def _pick_default_base(self):
        """A calm, ordinary payment to an individual: the starting point when the app
        builds a new payment from scratch."""
        if self.demo.empty or self.payments.empty:
            return None
        ok = self.demo[self.demo.index.isin(
            self.payments.index[self.payments["action"] == "allow"])]
        # prefer an everyday UPI payment to someone the customer has paid before,
        # with a known time of day and no call or screen share
        for want in [("cp_type", "individual"), ("channel_std", "UPI"),
                     ("first_time_payee", 0), ("sess_active_call", 0),
                     ("sess_screen_share", 0), ("s5_calls_24h", 0), ("s5_sms_links_24h", 0)]:
            col, val = want
            if col in ok:
                sub = ok[ok[col] == val]
                ok = sub if len(sub) else ok
        if "hour" in ok:
            sub = ok[ok["hour"].notna()]
            ok = sub if len(sub) else ok
        if "has_session" in ok:
            sub = ok[ok["has_session"] == 1]
            ok = sub if len(sub) else ok
        if ok.empty:
            return None
        ok = ok.assign(risk=self.payments.loc[ok.index, "risk"].values)
        return ok.sort_values("risk").iloc[len(ok) // 2]["txn_id"]

    def base_row(self, txn_id=None):
        tid = txn_id or self.default_base
        if tid is None:
            return {}, None
        if tid in self.demo.index:
            return explain.row_dicts(self.demo.loc[[tid]])[0], tid
        if tid in self.payments.index:   # only a few clues are stored for these
            return explain.row_dicts(self.payments.loc[[tid]])[0], tid
        raise KeyError(tid)

    def scored_signals(self):
        """App switches that change the model's score (S5 ones only if trained with S5)."""
        used = set(self.cols)
        booster = getattr(self, "booster", None)
        if booster is not None:   # only clues the trees actually split on
            used = {n for n, k in zip(booster.feature_name(),
                                      booster.feature_importance("split")) if k > 0}
        return [k for k, feats in S5_SWITCH_FEATURES.items() if used & feats]

    # ---------------------------------------------------------- live scoring
    def score_row(self, row, lang="en"):
        df = pd.DataFrame([{c: row.get(c) for c in set(self.cols) | {"amount", "cp_type"}}])
        x = model.encode(df, self.cols, self.cats)
        raw = float(self.booster.predict(x)[0])
        if row.get("cp_type") not in (None, "individual"):
            raw *= 0.01   # payments to shops, cash and banks never carried fraud
        contrib = self.booster.predict(x, pred_contrib=True)[0]
        risk, action = explain.risk_and_action(raw, self.cal)
        reasons = explain.reasons_for(row, contrib[:-1], self.cols)
        return {"risk": int(risk[0]), "action": str(action[0]), "raw_score": raw,
                "reasons": with_text(reasons, lang), "lang": lang}

    # ---------------------------------------------------------- stored payments
    def stored(self, txn_id, lang=None):
        r = self.payments.loc[txn_id]
        out = {k: _clean(v) for k, v in r.items() if k != "reasons"}
        lang = pick_lang(lang, r.get("preferred_language"))
        out["reasons"] = with_text(r["reasons"], lang)
        out["lang"] = lang
        out["bank_name"] = self.banks.get(str(r.get("bank_id")))
        return out


# ------------------------------------------------------------------ app → features
# the clues each S5 app switch sets in apply_changes
# a switch counts as scored only if the model uses its main clue (not just a side count)
S5_SWITCH_FEATURES = {
    "unknown_caller": {"s5_new_caller_30m", "s5_mins_since_new_caller"},
    "sms_link": {"s5_sms_link_60m", "s5_mins_since_sms_link"},
}


def apply_changes(row, req):
    """Turn the app's simple switches into the model's clues."""
    row = dict(row)
    if req.amount is not None:
        old = row.get("amount")
        old_share = row.get("share_of_balance")
        a = float(req.amount)
        row["amount"] = a
        row["log_amount"] = math.log1p(a)
        if row.get("acct_avg_amt_90d"):
            row["amt_vs_avg_90d"] = a / float(row["acct_avg_amt_90d"])
        if row.get("acct_max_amt_90d"):
            row["amt_vs_max_90d"] = a / float(row["acct_max_amt_90d"])
        if old and old_share:   # balance before = old amount / old share
            share = a * float(old_share) / float(old)
            row["share_of_balance"] = share
            row["drains_balance"] = int(share >= 0.9)
    session = {"on_call": "sess_active_call", "screen_share": "sess_screen_share",
               "new_device": "sess_new_device", "otp_login": "sess_otp_login",
               "new_payee_added": "sess_new_payee_added"}
    for field, col in session.items():
        v = getattr(req, field)
        if v is not None:
            row[col] = int(v)
            if v:
                row["has_session"] = 1
    if req.new_device:
        row["days_since_device_bind"] = 0.0
    if req.first_time_payee is not None:
        row["first_time_payee"] = int(req.first_time_payee)
        if req.first_time_payee:
            row.update(n_prior_to_payee=0, days_since_first_to_payee=None,
                       n_to_payee_24h=0, sum_to_payee_24h=0, sum_to_payee_7d=0)
    # S5 phone records: only meaningful when the model was trained with them
    if getattr(req, "unknown_caller", None):
        row.update(s5_new_caller_30m=1, s5_mins_since_new_caller=4.0,
                   s5_mins_since_call=min(4.0, row.get("s5_mins_since_call") or 4.0),
                   s5_calls_24h=(row.get("s5_calls_24h") or 0) + 1, s5_last_call_secs=180.0)
    if getattr(req, "sms_link", None):
        row.update(s5_sms_link_60m=1, s5_mins_since_sms_link=12.0,
                   s5_sms_links_24h=(row.get("s5_sms_links_24h") or 0) + 1,
                   s5_sms_24h=(row.get("s5_sms_24h") or 0) + 1)
    for k, v in (req.features or {}).items():
        row[k] = v
    return row


# ------------------------------------------------------------------ web app
def create_app(model_dir=None):
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse
    from pydantic import BaseModel, Field

    model_dir = model_dir or os.environ.get("CLEARFLAG_MODEL_DIR", "outputs")
    scorer = Scorer(model_dir)

    app = FastAPI(title="ClearFlag API",
                  description="Score a payment before the money leaves: risk 0-100, "
                              "ALLOW / VERIFY / HOLD and the top-3 reasons in English "
                              "and Kannada.")
    # the phone app and dashboard run on other addresses, so allow them to call us
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                       allow_headers=["*"])

    class ScoreRequest(BaseModel):
        base_txn_id: Optional[str] = Field(
            None, description="Start from this stored payment. Empty = an ordinary one.")
        amount: Optional[float] = Field(None, description="Amount in rupees")
        on_call: Optional[bool] = Field(None, description="Customer is on a phone call")
        screen_share: Optional[bool] = Field(None, description="Screen is being shared")
        new_device: Optional[bool] = Field(None, description="First payment from this phone")
        otp_login: Optional[bool] = Field(None, description="Logged in with OTP, not PIN")
        new_payee_added: Optional[bool] = Field(None, description="Payee added just now")
        first_time_payee: Optional[bool] = Field(None, description="Never paid them before")
        unknown_caller: Optional[bool] = Field(
            None, description="Unknown number called just before (S5; scored if the model has it)")
        sms_link: Optional[bool] = Field(
            None, description="SMS with a link just before (S5; scored if the model has it)")
        features: dict[str, Any] = Field(default_factory=dict,
                                         description="Advanced: set any clue directly")
        lang: Optional[str] = Field(None, description="'en' or 'kn'")

    @app.get("/api/health")
    def health():
        return {"ok": True, "model_dir": str(scorer.folder), "n_clues": len(scorer.cols),
                "stored_payments": int(len(scorer.payments)),
                "live_demo_payments": int(len(scorer.demo)),
                "default_base_txn_id": scorer.default_base,
                "scored_signals": scorer.scored_signals()}

    @app.post("/api/score")
    def score(req: ScoreRequest):
        try:
            base, base_id = scorer.base_row(req.base_txn_id)
        except KeyError:
            raise HTTPException(404, f"unknown payment {req.base_txn_id}")
        scored = scorer.scored_signals()
        req = req.model_copy(update={k: None for k in ("unknown_caller", "sms_link")
                                     if k not in scored})   # same rule as /api/health
        row = apply_changes(base, req)
        lang = pick_lang(req.lang, base.get("preferred_language"))
        out = scorer.score_row(row, lang)
        out.update(base_txn_id=base_id, amount=_clean(row.get("amount")),
                   full_clues=bool(base_id in scorer.demo.index) if base_id else False)
        return out

    @app.get("/api/payments")
    def payments(action: Optional[str] = Query(None, description="hold, verify or allow"),
                 bank_id: Optional[str] = None, min_risk: int = 0,
                 limit: int = Query(50, le=500), offset: int = 0,
                 lang: Optional[str] = None):
        df = scorer.payments
        if df.empty:
            return {"total": 0, "items": []}
        if action:
            df = df[df["action"] == action.lower()]
        if bank_id:
            df = df[df["bank_id"].astype(str) == bank_id]
        if min_risk:
            df = df[df["risk"] >= min_risk]
        page = df.iloc[offset:offset + limit]
        return {"total": int(len(df)),
                "items": [scorer.stored(t, lang) for t in page.index]}

    @app.get("/api/payments/{txn_id}")
    def one_payment(txn_id: str, lang: Optional[str] = None):
        if txn_id not in scorer.payments.index:
            raise HTTPException(404, f"unknown payment {txn_id}")
        return scorer.stored(txn_id, lang)

    @app.get("/api/summary")
    def summary():
        df = scorer.payments
        n_all = int(scorer.cal.get("n_payments", len(df)))
        if df.empty:
            return {"n_payments": n_all, "actions": {}, "banks": [], "top_reasons": []}
        hold = int((df["action"] == "hold").sum())
        verify = int((df["action"] == "verify").sum())
        banks = []
        if "bank_id" in df:
            g = df[df["action"] != "allow"].groupby("bank_id")["action"]
            for b, s in g:
                banks.append({"bank_id": str(b), "bank_name": scorer.banks.get(str(b)),
                              "hold": int((s == "hold").sum()),
                              "verify": int((s == "verify").sum())})
            banks.sort(key=lambda d: -(d["hold"] + d["verify"]))
        tally = {}
        for rs in df.loc[df["action"] == "hold", "reasons"]:
            for r in rs:
                tally[r["code"]] = tally.get(r["code"], 0) + 1
        top = sorted(tally.items(), key=lambda t: -t[1])[:10]
        return {"n_payments": n_all,
                "actions": {"hold": hold, "verify": verify,
                            "allow": max(n_all - hold - verify, 0)},
                "banks": banks,
                "top_reasons_on_hold": [{"code": c, "count": n} for c, n in top]}

    @app.get("/api/examples")
    def examples(lang: Optional[str] = None):
        """Ready-made payments for a live demo: a few HOLD, VERIFY and ALLOW ones,
        preferring ones whose reasons tell a clear scam story."""
        df = scorer.payments
        out = {}
        for act in ("hold", "verify", "allow"):
            sub = df[df["action"] == act]
            if act != "allow":
                story = sub[[any(r["code"] in explain.PRIORITY for r in rs)
                             for rs in sub["reasons"]]]
                sub = pd.concat([story, sub]).drop_duplicates("txn_id")
            out[act] = [scorer.stored(t, lang) for t in sub.index[:3]]
        return out

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "demo.html")

    app.state.scorer = scorer
    return app
