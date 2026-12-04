# ClearFlag
A simulated pre-payment fraud alarm for Karnataka co-operative banks. No real UPI, PIN, OTP, calls or transfers.

## Run locally
Requires Python 3.10+ and Node.js 20+.

Terminal 1 (from app/):
```sh
cd api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Windows activation: `.venv\Scripts\activate`.

Terminal 2 (from app/):
```sh
cd web
npm install
npm run dev
```
Open http://localhost:5173. API docs: http://localhost:8000/docs.

## Demo
Select a scenario, then Pay. Shop = 0 / allow; new contact on call = 60 / verify; high risk = 100 / hold. Night is context only, not a scored signal. Verify requires a 10-second wait before simulated OTP; cancellation is immediate. No real credentials are collected. Open Bank dashboard to review held payments with a required note. Search using the transaction ID shown on the customer screen. Totals use the current IST day; held today includes reviewed holds. Queue refreshes every five seconds.

## Assumed API contract
The referenced original contract was not supplied. POST `/check-payment` accepts payee, amount, and boolean signals defined in `api/main.py`. Returns the input fields plus txn_id, score, decision, reasons (up to three stable codes), status, created_at, note. GET `/payments/held` lists pending holds descending by amount. GET `/payments/totals` returns held_today, approved, rejected. GET `/payments/{txn_id}` looks up any checked payment. POST `/payments/{txn_id}/review` accepts `{"decision":"approved","note":"Customer confirmed"}` or rejected. Duplicate reviews return 409. All records are in memory and disappear on restart. Customer PIN/OTP/cancellation screens are local simulations; API status reflects risk decision, not settlement.

## Model and limitations
`api/scorer.py` contains the replaceable fake scorer. Thresholds: 0–29 allow, 30–69 verify, 70–100 hold. Scores and thresholds are illustrative. Kannada translations in `web/src/main.jsx` **need native speaker check**. The 30-minute callback is demo copy, not an actual service promise. No authentication, persistent storage, real device telemetry, bank integration, or payment execution. Do not deploy for real payments. Production requires authenticated roles, server-enforced verification, audit trails, privacy controls, validated scoring and bank-approved workflows.
