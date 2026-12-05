"""The API runs on the files the pipeline writes and answers the app and dashboard."""

import subprocess
import sys
from pathlib import Path

import pytest

from mock_data import make_mock

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from clearflag.api import create_app

    tmp = tmp_path_factory.mktemp("api")
    data = make_mock(str(tmp / "d5"))
    out = tmp / "out"
    for script, extra in [("02_build_features.py", ["--data", data]),
                          ("04_train_model.py", ["--features", str(out), "--max-rounds", "50"]),
                          ("05_explain.py", ["--features", str(out), "--model", str(out)]),
                          ("06_export_demo.py", ["--features", str(out), "--data", data])]:
        res = subprocess.run([sys.executable, str(REPO / "scripts" / script), *extra,
                              "--out", str(out)], capture_output=True, text=True)
        assert res.returncode == 0, script + res.stdout[-2000:] + res.stderr[-2000:]
    assert (out / "demo_features.parquet").exists() and (out / "banks.json").exists()
    return TestClient(create_app(str(out)))


def test_health(client):
    d = client.get("/api/health").json()
    assert d["ok"] and d["n_clues"] > 10 and d["stored_payments"] > 0
    assert d["live_demo_payments"] > 0 and d["default_base_txn_id"]


def test_score_returns_risk_action_reasons(client):
    d = client.post("/api/score", json={"amount": 5000, "lang": "en"}).json()
    assert 0 <= d["risk"] <= 100 and d["action"] in ("allow", "verify", "hold")
    assert d["full_clues"] is True
    for r in d["reasons"]:
        assert r["text_en"] and r["text_kn"] and r["text"] == r["text_en"]


def test_scam_switches_show_coaching_reasons_in_kannada(client):
    d = client.post("/api/score", json={"on_call": True, "screen_share": True,
                                        "first_time_payee": True, "lang": "kn"}).json()
    assert d["lang"] == "kn"
    for r in d["reasons"]:
        assert r["text"] == r["text_kn"]


def test_language_follows_customer_preference_by_default(client):
    d = client.get("/api/health").json()
    base = client.get(f"/api/payments/{d['default_base_txn_id']}").json()
    s = client.post("/api/score", json={}).json()
    assert s["lang"] == base["lang"]


def test_stored_payment_roundtrip(client):
    q = client.get("/api/payments", params={"action": "hold", "limit": 5}).json()
    assert q["total"] >= 1 and all(p["action"] == "hold" for p in q["items"])
    tid = q["items"][0]["txn_id"]
    one = client.get(f"/api/payments/{tid}").json()
    assert one["txn_id"] == tid and one["risk"] >= 75 and one["bank_name"]
    rescored = client.post("/api/score", json={"base_txn_id": tid}).json()
    assert rescored["base_txn_id"] == tid and rescored["full_clues"]
    assert rescored["risk"] == one["risk"]  # same payment, same model -> same answer


def test_unknown_payment_is_404(client):
    assert client.get("/api/payments/NOPE").status_code == 404
    assert client.post("/api/score", json={"base_txn_id": "NOPE"}).status_code == 404


def test_summary_and_examples(client):
    s = client.get("/api/summary").json()
    assert s["n_payments"] >= s["actions"]["hold"] + s["actions"]["verify"]
    assert s["banks"]
    e = client.get("/api/examples").json()
    assert set(e) == {"hold", "verify", "allow"}


def test_demo_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "ClearFlag" in r.text


def _load_app_api(model_dir, monkeypatch):
    """Import app/api/main.py fresh, with the model folder set."""
    import importlib

    monkeypatch.setenv("CLEARFLAG_MODEL_DIR", str(model_dir))
    monkeypatch.syspath_prepend(str(REPO / "app" / "api"))
    for name in ("scorer", "main"):
        sys.modules.pop(name, None)
    return importlib.import_module("main")


def test_phone_app_uses_the_real_model(client, monkeypatch):
    from fastapi.testclient import TestClient

    main = _load_app_api(client.app.state.scorer.folder, monkeypatch)
    app = TestClient(main.app)
    assert app.get("/health").json()["scorer"] == "model"
    d = app.post("/check-payment", json={"payee": "New contact", "amount": 8000,
                                         "on_call": True, "first_time_payee": True}).json()
    assert d["decision"] in ("allow", "verify", "hold") and 0 <= d["score"] <= 100
    assert all(r["text_en"] and r["text_kn"] for r in d["reasons"])


def test_phone_app_falls_back_without_model(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    main = _load_app_api(tmp_path, monkeypatch)
    app = TestClient(main.app)
    assert app.get("/health").json()["scorer"] == "fallback"
    d = app.post("/check-payment", json={"payee": "x", "amount": 40000,
                                         "screen_sharing": True, "new_device": True}).json()
    assert d["decision"] == "hold" and d["reasons"][0] == "screen_share"


def test_submission_script_writes_portal_format(client, tmp_path):
    import gzip

    folder = str(client.app.state.scorer.folder)
    res = subprocess.run([sys.executable, str(REPO / "scripts" / "07_write_submission.py"),
                          "--features", folder, "--model", folder, "--out", str(tmp_path)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    with gzip.open(tmp_path / "submission_fraud_transactions.csv.gz", "rt") as f:
        lines = f.read().splitlines()
    assert lines[0] == "txn_id,score" and len(lines) > 1
    ids = [ln.split(",")[0] for ln in lines[1:]]
    assert len(ids) == len(set(ids))


def test_preview_signals_are_shown_but_not_scored(client, monkeypatch):
    from fastapi.testclient import TestClient

    app = TestClient(_load_app_api(client.app.state.scorer.folder, monkeypatch).app)
    base = {"payee": "x", "amount": 8000, "on_call": True}
    a = app.post("/check-payment", json=base).json()
    b = app.post("/check-payment", json=dict(base, unknown_caller=True, sms_link=True,
                                            scam_app_recent=True)).json()
    assert b["unknown_caller"] and b["scam_app_recent"]
    assert (a["score"], a["decision"]) == (b["score"], b["decision"])


def test_s5_switches_scored_only_when_model_has_them(client):
    from types import SimpleNamespace

    from clearflag.api import apply_changes

    scorer = client.app.state.scorer
    assert scorer.scored_signals() == []          # mock model was trained without S5
    req = SimpleNamespace(amount=None, on_call=None, screen_share=None, new_device=None,
                          otp_login=None, new_payee_added=None, first_time_payee=None,
                          unknown_caller=True, sms_link=True, features={})
    row = apply_changes({}, req)
    assert row["s5_new_caller_30m"] == 1 and row["s5_sms_link_60m"] == 1
    fake = SimpleNamespace(cols=["amount", "s5_new_caller_30m", "s5_sms_link_60m"])
    assert type(scorer).scored_signals(fake) == ["unknown_caller", "sms_link"]
    side_only = SimpleNamespace(cols=["amount", "s5_calls_24h", "s5_sms_24h"])
    assert type(scorer).scored_signals(side_only) == []
