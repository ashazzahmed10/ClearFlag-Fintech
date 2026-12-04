"""
Stage 6 - Risk score 0-100, action and top-3 reasons (English + Kannada).

Uses the final model from step 4 (outputs/model.txt + model_meta.json).

  1. Scores every leaderboard payment and sets the bands:
       top 0.1% riskiest -> HOLD, next 0.9% -> VERIFY, rest -> ALLOW
     (saved to calibration.json so the app scores new payments the same way)
  2. Writes reasons for every HOLD and VERIFY payment, plus a sample of ALLOW ones,
     to explained_payments.parquet (this is what the bank dashboard shows)
  3. Shows which reasons appear most on reported frauds - useful for the pitch

Usage:
  python scripts/05_explain.py [--features outputs] [--model outputs] [--out outputs]
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from clearflag import explain, model  # noqa: E402
from clearflag.db import Tee  # noqa: E402

KEEP_COLS = ["txn_id", "account_id", "bank_id", "ts", "amount", "channel_std", "cp_type",
             "preferred_language", "sess_active_call", "sess_screen_share",
             "sess_new_device", "sess_otp_login", "sess_new_payee_added",
             "first_time_payee", "payee_n_prior", "payee_vpa_age_days"]


def load_model(folder):
    import lightgbm as lgb

    booster = lgb.Booster(model_file=os.path.join(folder, "model.txt"))
    with open(os.path.join(folder, "model_meta.json")) as f:
        meta = json.load(f)
    return booster, meta["features"], meta["categories"]


def raw_scores(booster, df, cols, cats):
    s = booster.predict(model.encode(df, cols, cats))
    # payments to shops, cash and banks never carried fraud
    return np.where(df["cp_type"].values == "individual", s, s * 0.01)


def explain_rows(booster, df, cols, cats):
    contrib = booster.predict(model.encode(df, cols, cats), pred_contrib=True)
    rows = explain.row_dicts(df[[c for c in df.columns if c in set(cols) | {"amount"}]])
    return [explain.reasons_for(r, c[:-1], cols) for r, c in zip(rows, contrib)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="outputs")
    p.add_argument("--model", default="outputs")
    p.add_argument("--out", default="outputs")
    p.add_argument("--allow-sample", type=int, default=2000,
                   help="how many ALLOW payments to keep for the demo")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.stdout = Tee(os.path.join(args.out, "explain_log.txt"))
    t0 = time.time()

    booster, cols, cats = load_model(args.model)
    eval_path = os.path.join(args.features, "features_eval.parquet")

    # ------------------------------------------------------------ 1. bands
    import pyarrow.parquet as pq

    print("1. SCORING ALL LEADERBOARD PAYMENTS")
    pf = pq.ParquetFile(eval_path)
    ids, raws = [], []
    for batch in pf.iter_batches(batch_size=500_000, columns=list(set(cols) | {"txn_id"})):
        part = batch.to_pandas()
        ids.append(part["txn_id"].values)
        raws.append(raw_scores(booster, part, cols, cats))
    ids, raws = np.concatenate(ids), np.concatenate(raws)
    cal = explain.make_calibration(raws)
    with open(os.path.join(args.out, "calibration.json"), "w") as f:
        json.dump(cal, f)
    risk, action = explain.risk_and_action(raws, cal)
    counts = Counter(action.tolist())
    print(f"  {len(ids):,} payments: ALLOW {counts['allow']:,}   VERIFY {counts['verify']:,}"
          f"   HOLD {counts['hold']:,}")

    # ------------------------------------------------------------ 2. reasons
    print("\n2. REASONS FOR HOLD / VERIFY PAYMENTS (+ a sample of ALLOW for the demo)")
    rng = np.random.default_rng(42)
    allow_idx = np.flatnonzero(action == "allow")
    pick = np.concatenate([
        np.flatnonzero(action != "allow"),
        rng.choice(allow_idx, size=min(args.allow_sample, allow_idx.size), replace=False),
    ])
    import duckdb
    import pyarrow as pa

    chosen = pa.table({"txn_id": pa.array(ids[pick].astype(str).tolist()),
                       "risk": pa.array(risk[pick].tolist()),
                       "action": pa.array(action[pick].astype(str).tolist()),
                       "raw_score": pa.array(raws[pick].tolist())})
    con = duckdb.connect()
    con.register("chosen", chosen)
    df = con.execute(
        f"SELECT f.*, c.risk, c.action, c.raw_score FROM read_parquet('{eval_path}') f "
        "JOIN chosen c USING (txn_id)"
    ).df()
    df["reasons"] = [explain.to_json(r) for r in explain_rows(booster, df, cols, cats)]
    out_cols = [c for c in KEEP_COLS if c in df.columns] + ["risk", "action", "raw_score",
                                                           "reasons"]
    df = df[out_cols].sort_values("raw_score", ascending=False)
    out_path = os.path.join(args.out, "explained_payments.parquet")
    df.to_parquet(out_path, index=False)
    print(f"  wrote {out_path} ({len(df):,} payments)")

    def show(title, sub, n):
        print(f"\n  {title}")
        for _, r in sub.head(n).iterrows():
            print(f"    {r.txn_id}  {explain.rupees(r.amount)} via {r.channel_std}  "
                  f"risk {r.risk} -> {r.action.upper()}")
            for reason in json.loads(r.reasons):
                print(f"       - {reason['text_en']}")
                print(f"         {reason['text_kn']}")

    show("Examples - HOLD:", df[df.action == "hold"], 3)
    show("Examples - VERIFY:", df[df.action == "verify"].iloc[::500], 3)
    show("Examples - ALLOW:", df[df.action == "allow"], 2)

    tally = Counter(x["code"] for r in df[df.action == "hold"].reasons for x in json.loads(r))
    print("\n  Most common reasons on HOLD payments:")
    for code, n in tally.most_common(10):
        print(f"    {code:<22} {n:>7,}")

    # ------------------------------------------------------------ 3. known frauds
    train_path = os.path.join(args.features, "features_train.parquet")
    if os.path.exists(train_path):
        print("\n3. REASONS ON REPORTED FRAUDS (training months)")
        fr = model.load(train_path)
        fr = fr[fr.is_fraud == 1]
        reasons = explain_rows(booster, fr, cols, cats)
        tally = Counter(x["code"] for r in reasons for x in r)
        none = sum(1 for r in reasons if not r)
        print(f"  {len(fr):,} frauds; {none:,} got no reason we could show")
        for code, n in tally.most_common(15):
            print(f"    {code:<22} {n:>6,}  ({100 * n / len(fr):.0f}% of frauds)")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
