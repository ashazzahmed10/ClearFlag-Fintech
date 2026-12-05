# ClearFlag

**A fraud alarm that checks a payment before the money leaves, built for small co-operative and regional banks.**

Team CodeZephyr (Mohammed Ashaz Ahmed, Musavir Mehdi Mir) · FinTech Innovation Hackathon 2026, Mangaluru (AIMIT, RBIH) · Track 1: fraud detection

---

## The idea

UPI scams empty accounts in minutes. Big payment apps now warn their own users, but small co-operative and regional banks have no team to build that, so their customers (often rural, older or new to UPI) are left unprotected.

ClearFlag plugs into a bank's app. Before each payment it gives a **risk score from 0 to 100**, the **top three reasons in plain Kannada or English**, and an action: **allow**, **verify** (OTP + call) or **hold** for the bank to review.

It answers four questions about every payment:

| Check | Examples of signals |
|---|---|
| 1. Is this normal for you? | amount vs your usual, several payments in a short time, share of balance used |
| 2. Who is receiving it? | first time you pay them, UPI ID created days ago, many new payers arriving, negative registry |
| 3. Is your phone OK? | new device just bound, mobile number just changed (SIM swap) |
| 4. Is someone coaching you? | on a phone call, screen sharing, new payee added, OTP login |

Every feature uses only information from **before** the payment, so the same logic can run live.

## Repository layout

```
├── scripts/
│   ├── 01_explore_d5.py        Step 1: explore the dataset (counts, labels, banks, signals)
│   ├── 02_build_features.py    Step 2: build the feature table + lift report
│   ├── 03_inspect_ids.py       Step 2b: check how payee IDs link to the D3 payee tables
│   ├── 04_train_model.py       Steps 4-5: rules baseline, model, leaderboard file
│   ├── 05_explain.py           Step 6: risk 0-100, allow/verify/hold, top-3 reasons (EN + KN)
│   ├── 06_export_demo.py       Step 8: small extra files for live demos (demo_features, banks)
│   ├── 07_write_submission.py  Step 7: leaderboard file from the saved model
│   ├── 08_s5_features.py       Optional: S5 scam-call / SMS clues (--inspect first)
│   └── serve_api.py            Step 8: start the API + demo page on your laptop
├── src/clearflag/
│   ├── config.py               dates, channels, table paths: change settings here
│   ├── db.py                   finding the data, DuckDB helpers
│   ├── features.py             all feature SQL (past-only windows, joins)
│   ├── model.py                rules baseline, LightGBM training, scoring helpers
│   ├── explain.py              risk bands and reason sentences (English + Kannada)
│   ├── api.py                  the API the phone app and bank dashboard call
│   ├── static/demo.html        built-in demo page (phone screen + bank queue)
│   └── report.py               lift report (which features separate fraud)
├── tests/
│   ├── mock_data.py            small fake dataset with the same columns as D5
│   └── test_pipeline.py        end-to-end tests with exact expected values
├── docs/
│   └── DATA_NOTES.md           what we learned about the data, and the decisions it led to
└── requirements.txt
```

## Running it on Kaggle

The data is large (D5 alone has 67M transactions), so run on Kaggle where it already lives.

1. Create a notebook and **Add Input** → `fih26-d5-lite-sample`.
2. In a cell:

```bash
!git clone https://github.com/ashazzahmed10/ClearFlag-Fintech.git
%cd ClearFlag-Fintech
!pip install -q duckdb
```

3. Explore the data (a few minutes):

```bash
!python scripts/01_explore_d5.py
```

4. Build features. Do a quick 10% test first, then the full run:

```bash
!python scripts/02_build_features.py --account-sample 0.1 --out outputs_test
!python scripts/02_build_features.py --out outputs --memory-limit 24GB
# temporary work files go to /tmp (more space than /kaggle/working)
```

5. Train the model and write the leaderboard file (~10 minutes):

```bash
!pip install -q lightgbm
!python scripts/04_train_model.py --features outputs --out outputs
```

6. Risk scores, actions and reasons (~5 minutes):

```bash
!python scripts/05_explain.py --features outputs --model outputs --out outputs
```

7. Extra files for the live demo (~2 minutes):

```bash
!python scripts/06_export_demo.py --features outputs --out outputs
```

Optional, S5 scam calls and SMS (add the organisers' S5 dataset as an input first). `--inspect` only looks and changes nothing; the second command adds the `s5_*` clues to the feature files, after which you rerun steps 5-7 (`04`, `05`, `06`):

```bash
!python scripts/08_s5_features.py --inspect --out outputs
!python scripts/08_s5_features.py --features outputs --out outputs
```

The data folder is found automatically. If not, add `--data /kaggle/input/...` (and `--s5 /kaggle/input/...` for S5).
Outputs (`features_train.parquet`, `features_eval.parquet`, logs) go to the `--out` folder. Download the `*_log.txt` files to share results.

## Running the API (on your laptop)

Put these files from Kaggle's `outputs/` into one folder, e.g. `outputs/`:
`model.txt`, `model_meta.json`, `calibration.json`, `explained_payments.parquet`,
and if you have them `demo_features.parquet` and `banks.json` (from step 7).

```bash
pip install -r requirements.txt
python scripts/serve_api.py --model-dir outputs
```

Open http://localhost:8000 for the demo page, or http://localhost:8000/docs for every endpoint.
A phone on the same Wi-Fi reaches it at `http://<laptop IP>:8000`.

| Endpoint | Who uses it | What it does |
|---|---|---|
| `POST /api/score` | phone app | score a payment live: `{"amount": 48000, "on_call": true, "first_time_payee": true, "lang": "kn"}` → risk 0-100, action, top-3 reasons |
| `GET /api/payments?action=hold&bank_id=...` | bank dashboard | review queue with reasons |
| `GET /api/payments/{txn_id}` | both | one scored payment |
| `GET /api/summary` | bank dashboard | counts per action and bank, most common reasons |
| `GET /api/examples` | demo | ready-made HOLD / VERIFY / ALLOW payments |

Without `demo_features.parquet`, `/api/score` only knows the switches you send, so its scores are rougher. Stored payments are always exact.

## Running the tests

```bash
pip install -r requirements.txt
pytest -q
```

The tests build a small fake dataset and check exact values. For example, two payments in the same second must not count each other as history, and a fraud payment to a 2-day-old UPI ID must show `payee_vpa_age_days ≈ 2.4`. GitHub runs them on every push and pull request.

## Data and evaluation in one paragraph

We use the organisers' synthetic banking data (5 banks, about 1M customers, Apr 2024 to Mar 2026): **D1** transactions and labels, **D3** devices, sessions and payees, **S5** calls and messages, and **D5**, a 15% sample of D1 + D3 for development. Training labels end on 2025-09-30. The leaderboard scores every successful debit from Oct 2025 to Mar 2026 by **average precision**. Details, numbers and caveats are in [docs/DATA_NOTES.md](docs/DATA_NOTES.md).

## Roadmap

- [x] Explore D5 (`01_explore_d5.py`)
- [x] Feature table + lift report (`02_build_features.py`), tested on 10% of D5
- [x] Payee ID check (`03_inspect_ids.py`) and payee linking fix
- [x] Full D5 feature run (21M training payments, 6,154 frauds, 8.9M leaderboard payments)
- [x] Rules baseline: AP 0.26 on Apr–Jun 2025 (`04_train_model.py`)
- [x] LightGBM model: AP 0.56; riskiest 0.1% of payments hold 76% of frauds, top 1% hold 94% (`04_train_model.py`)
- [x] Risk 0–100, allow/verify/hold and top-3 reasons in English and Kannada (`05_explain.py`). Kannada needs a native speaker's check
- [x] Leaderboard file (`07_write_submission.py`, `txn_id,score`, gzipped for the FIH portal)
- [ ] S5 call and message features: code ready (`08_s5_features.py`), waiting for a Kaggle run to measure the gain
- [x] API + built-in demo page (`serve_api.py`)
- [ ] Connect the customer app and bank dashboard (Musavir) to the API

## Working on this repo

- `main` always works. New work goes on a branch (`feature/...`, `fix/...`) and is merged through a pull request after the tests pass.
- Never commit data, outputs or keys. `.gitignore` already blocks `*.parquet`, `outputs/`, `kaggle.json` and `.env`.
- Settings live in `src/clearflag/config.py`, not inside scripts.
- When you add a feature, add it to `report.py` so it appears in the lift report, and test it in `tests/`.
