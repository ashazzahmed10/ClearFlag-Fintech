# Data notes

What we learned from exploring the D5 Lite Sample (run on 2026-12-04 with `scripts/01_explore_d5.py`), and the decisions it led to. Numbers are for D5 (15% of customers) unless stated.

## Datasets we use

| Dataset | Use |
|---|---|
| D5 Lite sample | Development: same columns as D1 + D3 + D4 for 15% of customers |
| D1 Core banking | Full-scale transactions and labels (`fraud_transactions_reported`) |
| D3 Digital context | Device bindings, mobile number changes, app sessions, payee registry, negative registry |
| S5 Scam artefacts | Calls, messages, phone numbers with FRI tier. Joins D1 by customer and txn (not used yet) |

Not used: D2-A to D2-E (raw versions of D1 for a data-cleaning task), D4 (lending), and S0–S4, S6–S8 (a separate synthetic world that does not join D1). S7 (public RBI documents) is optional.

## Official tasks that match ClearFlag

| Task | Unit | Metric |
|---|---|---|
| D1 Task 2: fraud transaction scoring (main) | `txn_id`, every successful debit 2025-10-01 to 2026-03-31 (12,079,884 in D5) | average precision |
| D3 Task 1: payment-session scoring | `session_id` with a linked transaction | average precision |

The label means "a payment made by a victim of fraud" (scam payments plus account takeover), **whether or not it was reported**. Training labels contain reported frauds only, so unlabelled does not mean genuine.

## Key findings

**Fraud is very rare.** 6,214 reported frauds among 27.5M successful training debits, or 0.023% (1 in about 4,400). A random ranking scores an average precision of about 0.0002.

**Fraud only appears in transfer channels.**

| Channel | Frauds | Share |
|---|---|---|
| UPI | 4,407 | 71% |
| IMPS | 1,003 | 16% |
| RTGS | 335 | 5% |
| OTHER | 289 | 5% |
| NEFT | 180 | 3% |

There are none in ATM, POS, cash, AePS, charges, cheque, NACH or internal. **Decision:** score transfer debits only, and give everything else the lowest score.

**App-session signals are strong** (training sessions linked to a payment):

| Signal | Fraud sessions | Normal sessions |
|---|---|---|
| New payee added | 80.0% | 6.1% |
| Screen sharing | 10.6% | 0.2% |
| On a phone call | 17.5% | 1.8% |

OTP login: 1.47% of OTP sessions are fraud, against about 0.12% for MPIN, biometric or password.

**Scams are usually several payments.** Of 1,581 victim accounts, 76% have 2 or more fraud payments, and some have up to 27. **Decision:** burst features (repeat payments to a new payee, new payees in the last day or week).

**Fraud happens mostly in the daytime.** It peaks from 12:00 to 20:00, and only about 22% falls between 00:00 and 06:00.

**Sahyadri National Bank** (rural, pensioners) has 60% of the frauds, about 4× Meridian's rate per debit.

## Data quality by bank

| Bank | Time precision | Balance | App sessions | Reported frauds |
|---|---|---|---|---|
| Sahyadri National Bank | second | yes | yes | 3,724 |
| Meridian Bank | **date only** | **none** | yes | 1,513 |
| Swift Payments Bank | second | yes | **none** | 495 |
| Unnati Small Finance Bank | second | yes | yes | 330 |
| Deccan Urban Co-operative Bank | minute | yes | **none** | 152 |

- Meridian: hour, 1-hour bursts and balance features are NULL. Its raw export (D2-B `upi_txn`, `daily_balance`) could restore them later.
- Deccan Co-op and Swift have no app sessions, so checks 3 and 4 do not exist for them. **Pitch angle:** compare the model with and without session signals to show what co-op banks are missing.
- 48.8% of reported frauds have a linked app session, but only 1.6–9.3% of all debits do.

## Report lag and validation

Days from payment to report: median 4, p75 17, p90 42, max 314. Sep 2025 shows 241 frauds against about 440 in earlier months because recent frauds are not reported yet.

**Decision:** fit on Apr 2024–Mar 2025 and validate on Apr–Jun 2025. Do not judge the model on Aug–Sep 2025. The final model trains on everything up to Sep 2025.

## Complaints

All 1,784 complaints have a stated RRN, amount and date. Harmonised transactions have no RRN, so we match on account + amount + date (`label_complaint`). Categories give real scam types for reasons and the pitch: link/KYC update, refund QR, investment app, threat call/arrest, task job, SIM stopped working, screen share app, loan app harassment, blackmail, unauthorised debit, and online purchase not delivered.

## Leakage rules we follow

- Features use only rows with a timestamp strictly before the payment. Same-second payments do not see each other, and for Meridian (date only) the same day is excluded.
- Snapshot fields (account status, lien amount, KYC risk rating, S5 FRI tier and complaint counts) are as of the data cut and are not used for earlier payments.
- `report_date` is a label field, never a feature.
- Session `events_count` covers the whole session, including after the payment. It is kept for now but marked as a mild leakage risk.
