"""
Step 7 - write the leaderboard file from the saved model, without retraining (~3-5 min).

  python scripts/07_write_submission.py --features outputs --model outputs --out outputs

Writes submission_fraud_transactions.csv.gz with the header the portal expects:
    txn_id,score
Upload the .csv.gz as it is (the portal accepts .csv, .csv.gz or .zip).
"""

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from clearflag import model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="outputs")
    p.add_argument("--model", default="outputs")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    import lightgbm as lgb
    import pyarrow.parquet as pq

    booster = lgb.Booster(model_file=os.path.join(args.model, "model.txt"))
    meta = json.load(open(os.path.join(args.model, "model_meta.json")))
    cols, cats = meta["features"], meta["categories"]

    pf = pq.ParquetFile(os.path.join(args.features, "features_eval.parquet"))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "submission_fraud_transactions.csv.gz")
    n = 0
    seen = set()
    with gzip.open(path, "wt") as out:
        out.write("txn_id,score\n")
        for batch in pf.iter_batches(batch_size=500_000, columns=list(set(cols) | {"txn_id"})):
            part = batch.to_pandas()
            s = booster.predict(model.encode(part, cols, cats))
            # payments to shops, cash and banks never carried fraud
            s = np.where(part["cp_type"].values == "individual", s, s * 0.01)
            for t, v in zip(part["txn_id"].values, s):
                if t in seen:
                    continue
                seen.add(t)
                out.write(f"{t},{v:.8f}\n")
                n += 1
            print(f"  scored {n:,} payments", end="\r")
    mb = os.path.getsize(path) / 1e6
    print(f"\nwrote {path} ({n:,} rows, {mb:.0f} MB)")
    print("Debits not in the file (ATM, POS, cash, ...) get the lowest score automatically.")


if __name__ == "__main__":
    main()
