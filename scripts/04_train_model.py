"""
Stage 4 + 5 - Rules baseline, then the LightGBM model, then the leaderboard file.

What it does, in order:
  1. Loads features_train.parquet (from step 2) and splits it by time:
       learn on Apr 2024 - Mar 2025, test on Apr - Jun 2025
  2. Rules baseline: counts red flags (screen share, new phone, ...). No learning.
  3. Model with all clues          -> score on the test months
  4. Model without app-session clues (what a bank with no app data would get)
  5. Final model: retrained on every labelled month (Apr 2024 - Sep 2025)
  6. Scores every payment in features_eval.parquet -> submission CSV (txn_id,score)

Outputs (in --out):
  model.txt                         the trained model (LightGBM format)
  model_meta.json                   feature list, categories, results
  submission_fraud_transactions.csv leaderboard file (D1/D5 task 2 format)
  train_model_log.txt               everything printed below

Usage:
  python scripts/04_train_model.py [--features outputs] [--out outputs]
                                   [--no-eval] [--max-rounds 3000]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from clearflag import config, model  # noqa: E402
from clearflag.db import Tee  # noqa: E402


def pct(x):
    return f"{100 * x:.1f}%"


def show_result(name, y, score, w):
    a = model.ap(y, score, w)
    c = model.catch_rates(y, score, w)
    print(f"  {name:<34} AP {a:.4f}   catches "
          + "   ".join(f"{pct(v)} in top {100 * b:g}%" for b, v in c.items()))
    return a, c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="outputs", help="folder with features_*.parquet")
    p.add_argument("--out", default="outputs")
    p.add_argument("--no-eval", action="store_true", help="skip scoring the leaderboard file")
    p.add_argument("--max-rounds", type=int, default=3000)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.stdout = Tee(os.path.join(args.out, "train_model_log.txt"))
    t0 = time.time()

    # ------------------------------------------------------------ 1. data
    df = model.load(os.path.join(args.features, "features_train.parquet"))
    fit, valid = model.split(df)
    print("1. DATA")
    print(f"  all labelled rows   {len(df):>10,}  frauds {int(df.is_fraud.sum()):,}")
    print(f"  learn on (to {config.FIT_END[:10]})  {len(fit):>10,}  frauds {int(fit.is_fraud.sum()):,}")
    print(f"  test on ({config.VALID_START} to {config.VALID_END[:10]})"
          f"  {len(valid):>10,}  frauds {int(valid.is_fraud.sum()):,}")
    y, w = valid["is_fraud"].values, valid["sample_weight"].values
    base_rate = float((y * 1.0).sum() / w.sum())
    print(f"  fraud rate in test months: {100 * base_rate:.4f}% "
          f"(a random guess scores AP ~ {base_rate:.4f})")

    results = {"random_ap": base_rate}

    # ------------------------------------------------------------ 2. rules
    print("\n2. RULES BASELINE (count red flags, no learning) - the bar to beat")
    a, c = show_result("rules", y, model.rules_score(valid).values, w)
    results["rules"] = {"ap": a, "catch": c}

    # ------------------------------------------------------------ 3. model, all clues
    print("\n3. MODEL WITH ALL CLUES")
    cols = model.feature_columns(df)
    cats = model.make_categories(fit, cols)
    print(f"  {len(cols)} clues, {len(cats)} of them text categories")
    booster = model.train(fit, valid, cols, cats, rounds=args.max_rounds)
    best = booster.best_iteration or booster.current_iteration()
    score = booster.predict(model.encode(valid, cols, cats), num_iteration=best)
    a, c = show_result(f"model (best round {best})", y, score, w)
    results["model_all"] = {"ap": a, "catch": c, "best_round": best}

    print("\n  How much each clue helped (share of total gain), top 25:")
    for name, g in model.importance(booster):
        print(f"    {name:<32} {g:>5}%")

    print("\n  Score by bank (test months):")
    for bank, g in valid.assign(_s=score).groupby("bank_id"):
        if g.is_fraud.sum() > 0:
            print(f"    {bank:<16} frauds {int(g.is_fraud.sum()):>5}   AP "
                  f"{model.ap(g.is_fraud, g._s, g.sample_weight):.4f}")

    # ------------------------------------------------------------ 4. no app clues
    print("\n4. MODEL WITHOUT APP-SESSION CLUES (what banks with no app data get)")
    cols_na = model.feature_columns(df, drop_session=True)
    cats_na = model.make_categories(fit, cols_na)
    b_na = model.train(fit, valid, cols_na, cats_na, rounds=args.max_rounds)
    s_na = b_na.predict(model.encode(valid, cols_na, cats_na),
                        num_iteration=b_na.best_iteration or b_na.current_iteration())
    a, c = show_result("model, no app clues", y, s_na, w)
    results["model_no_app"] = {"ap": a, "catch": c}

    # ------------------------------------------------------------ 4b. without S5
    if any(model.is_s5(c) for c in cols):
        print("\n4b. MODEL WITHOUT S5 CALL/SMS CLUES (to measure what S5 adds)")
        cols_ns = model.feature_columns(df, drop_s5=True)
        cats_ns = model.make_categories(fit, cols_ns)
        b_ns = model.train(fit, valid, cols_ns, cats_ns, rounds=args.max_rounds)
        s_ns = b_ns.predict(model.encode(valid, cols_ns, cats_ns),
                            num_iteration=b_ns.best_iteration or b_ns.current_iteration())
        a, c = show_result("model, no S5 clues", y, s_ns, w)
        results["model_no_s5"] = {"ap": a, "catch": c}
        gain = results["model_all"]["ap"] - a
        print(f"  S5 clues add {gain:+.4f} AP ({results['model_all']['ap']:.4f} vs {a:.4f})")

    # ------------------------------------------------------------ 5. final model
    print("\n5. FINAL MODEL (retrained on every labelled month)")
    final = model.train_final(df, cols, cats, best)
    model_path = os.path.join(args.out, "model.txt")
    final.save_model(model_path)
    meta = {"features": cols, "categories": cats, "rounds": final.current_iteration(),
            "results": {k: v for k, v in results.items()}}
    with open(os.path.join(args.out, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print(f"  saved {model_path} ({final.current_iteration()} rounds)")

    # ------------------------------------------------------------ 6. leaderboard file
    if not args.no_eval:
        import pyarrow.parquet as pq

        print("\n6. SCORING THE LEADERBOARD PAYMENTS")
        eval_path = os.path.join(args.features, "features_eval.parquet")
        sub_path = os.path.join(args.out, "submission_fraud_transactions.csv")
        pf = pq.ParquetFile(eval_path)
        n = 0
        with open(sub_path, "w") as out:
            out.write("txn_id,score\n")
            for batch in pf.iter_batches(batch_size=500_000):
                part = batch.to_pandas()
                s = final.predict(model.encode(part, cols, cats))
                s = np.where(part["cp_type"].values == "individual", s, s * 0.01)
                out.writelines(f"{t},{v:.8f}\n" for t, v in zip(part["txn_id"].values, s))
                n += len(part)
                print(f"  scored {n:,} payments", end="\r")
        print(f"\n  wrote {sub_path} ({n:,} rows). Debits not listed (ATM, POS, cash, ...) "
              "get the lowest score automatically.")

    print("\nSUMMARY")
    print(f"  random guess AP       {results['random_ap']:.4f}")
    print(f"  rules baseline AP     {results['rules']['ap']:.4f}")
    print(f"  model AP              {results['model_all']['ap']:.4f}")
    print(f"  model, no app clues   {results['model_no_app']['ap']:.4f}")
    if "model_no_s5" in results:
        print(f"  model, no S5 clues    {results['model_no_s5']['ap']:.4f}")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
