"""End-to-end tests on the mock dataset (no real data needed)."""

import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

from mock_data import make_mock

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mock_root(tmp_path_factory):
    return str(make_mock(str(tmp_path_factory.mktemp("d5"))))


@pytest.fixture(scope="module")
def built(mock_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    cmd = [
        sys.executable, str(REPO / "scripts/02_build_features.py"),
        "--data", mock_root, "--out", str(out), "--neg-rate", "1.0",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    return out


def rows(path, sql):
    con = duckdb.connect()
    con.execute(f"CREATE VIEW f AS SELECT * FROM read_parquet('{path}')")
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def known(built, txn_id, period="train"):
    r = rows(built / f"features_{period}.parquet", f"SELECT * FROM f WHERE txn_id = '{txn_id}'")
    assert len(r) == 1, f"{txn_id} missing or duplicated"
    return r[0]


def test_explore_runs(mock_root, tmp_path):
    out = tmp_path / "explore.txt"
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts/01_explore_d5.py"), "--data", mock_root,
         "--out", str(out)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    text = out.read_text()
    assert "failed" not in text, text[text.find("failed") - 500:][:1000]
    assert "SCORING SCOPE" in text


def test_outputs_exist(built):
    for name in ["features_train.parquet", "features_eval.parquet", "build_features_log.txt"]:
        assert (built / name).exists(), name
    assert not (built / "work.duckdb").exists()


def test_no_duplicates_and_only_transfers(built):
    for period in ["train", "eval"]:
        r = rows(built / f"features_{period}.parquet",
                 "SELECT count(*) n, count(DISTINCT txn_id) d, "
                 "sum(CASE WHEN channel_std IN ('ATM','POS','CHARGES') THEN 1 ELSE 0 END) bad "
                 "FROM f")[0]
        assert r["n"] == r["d"] and r["n"] > 0
        assert r["bad"] == 0


def test_periods(built):
    r = rows(built / "features_eval.parquet",
             "SELECT min(ts) lo, max(ts) hi, sum(is_fraud) fr FROM f")[0]
    assert str(r["lo"]) >= "2025-10-01" and r["fr"] == 0
    r = rows(built / "features_train.parquet", "SELECT max(ts) hi FROM f")[0]
    assert str(r["hi"]) <= "2025-09-30 23:59:59"


def test_same_second_payments_do_not_see_each_other(built):
    assert known(built, "K1")["acct_n_prior"] == 0
    assert known(built, "K2")["acct_n_prior"] == 0
    assert known(built, "K1")["first_time_payee"] == 1
    assert known(built, "K2")["first_time_payee"] == 1


def test_burst_features(built):
    k3 = known(built, "K3")
    assert k3["acct_n_1h"] == 2
    assert k3["acct_sum_1h"] == pytest.approx(800)
    assert k3["first_time_payee"] == 0
    assert k3["n_prior_to_payee"] == 1
    assert k3["n_to_payee_24h"] == 1
    assert k3["acct_new_payees_24h"] == 2


def test_fraud_payment_features(built):
    k4 = known(built, "K4")
    assert k4["is_fraud"] == 1 and k4["label_complaint"] == 1
    assert k4["first_time_payee"] == 1
    assert k4["acct_n_prior"] == 3
    assert k4["acct_n_24h"] == 0
    assert k4["acct_new_payees_7d"] == 2
    assert k4["amt_vs_avg_90d"] == pytest.approx(27.0)
    assert k4["share_of_balance"] == pytest.approx(9000 / 9500)
    assert k4["days_since_device_bind"] == pytest.approx(13 / 24, abs=1e-3)
    assert k4["days_since_mobile_change"] == pytest.approx(15 / 24, abs=1e-3)
    assert k4["payee_vpa_age_days"] == pytest.approx(57 / 24, abs=1e-3)
    assert k4["payee_on_negative_list"] == 1
    assert k4["sess_active_call"] == 1 and k4["sess_otp_login"] == 1
    assert k4["customer_age"] == 65
    assert k4["payee_link_method"] == "network"
    assert k4["payee_bank_age_days"] == pytest.approx(0)


def test_unknown_payee_is_not_a_repeat_payee(built):
    for t in ["K7", "K8"]:
        k = known(built, t)
        assert k["first_time_payee"] is None and k["n_prior_to_payee"] is None
        assert k["payee_ref"] is None


def test_hidden_upi_ids_link_to_registry(built):
    r = rows(built / "features_train.parquet",
             "SELECT payee_link_method m, count(*) n FROM f "
             "WHERE cp_type = 'individual' AND channel_std = 'UPI' GROUP BY 1")
    by = {x["m"]: x["n"] for x in r}
    assert by.get("mask", 0) > 0 and by.get("network", 0) > 0
    r = rows(built / "features_train.parquet",
             "SELECT count(*) n FROM f WHERE bank_id = 'BNK_MER' AND channel_std = 'UPI' "
             "AND cp_type = 'individual' AND payee_vpa_age_days IS NULL")[0]
    assert r["n"] == 0


def test_eval_row(built):
    k5 = known(built, "K5", "eval")
    assert k5["first_time_payee"] == 0 and k5["n_prior_to_payee"] == 3


def test_overdrawn_account_has_no_balance_share(built):
    k6 = known(built, "K6")
    assert k6["share_of_balance"] is None and k6["drains_balance"] is None


def test_lift_report_has_no_failures(built):
    log = (built / "build_features_log.txt").read_text()
    assert "failed" not in log, log[log.find("failed") - 300:][:800]
    assert "NUMERIC FEATURES" in log


def test_inspect_ids_runs(mock_root, tmp_path):
    out = tmp_path / "inspect.txt"
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts/03_inspect_ids.py"), "--data", mock_root,
         "--out", str(out)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    text = out.read_text()
    assert "failed" not in text, text[text.find("failed") - 500:][:1000]
    assert "NEGATIVE REGISTRY" in text


def test_negative_sampling_weights(mock_root, tmp_path):
    out = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts/02_build_features.py"), "--data", mock_root,
         "--out", str(out), "--neg-rate", "0.2", "--no-eval"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    r = rows(out / "features_train.parquet",
             "SELECT min(sample_weight) lo, max(sample_weight) hi, "
             "sum(CASE WHEN is_fraud = 1 AND sample_weight <> 1 THEN 1 ELSE 0 END) bad FROM f")[0]
    assert r["lo"] == 1.0 and r["hi"] == pytest.approx(5.0) and r["bad"] == 0
    assert not (out / "features_eval.parquet").exists()


def test_train_model_runs(built, tmp_path):
    out = tmp_path / "model_out"
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts/04_train_model.py"), "--features", str(built),
         "--out", str(out), "--max-rounds", "50"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    for name in ["model.txt", "model_meta.json", "submission_fraud_transactions.csv",
                 "train_model_log.txt"]:
        assert (out / name).exists(), name
    sub = (out / "submission_fraud_transactions.csv").read_text().splitlines()
    assert sub[0] == "txn_id,score"
    n_eval = rows(built / "features_eval.parquet", "SELECT count(*) n FROM f")[0]["n"]
    assert len(sub) - 1 == n_eval
    log = (out / "train_model_log.txt").read_text()
    assert "rules baseline AP" in log and "model, no app clues" in log
