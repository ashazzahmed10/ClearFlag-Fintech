# Data notes

What we learned from exploring the D5 Lite Sample (run on 2026-12-04 with `scripts/01_explore_d5.py`), and the decisions it led to. Numbers are for D5 (15% of customers) unless stated.

## Datasets we use

| Dataset | Use |
|---|---|
| D5 Lite sample | Development: same columns as D1 + D3 + D4 for 15% of customers |
| D1 Core banking | Full-scale transactions and labels (`fraud_transactions_reported`) |
| D3 Digital context | Device bindings, mobile number changes, app sessions, payee registry, negative registry |
| S5 Scam artefacts | Calls, messages, phone numbers with FRI tier. Joins D1 by customer and txn. Clues in `08_s5_features.py` (customer + time only; the txn link is never used) |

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

**Most fraud happens in the daytime, but a night payment is riskier.** Frauds peak from 12:00 to 20:00, and only about 22% fall between 00:00 and 06:00. Normal payments are much rarer at night, though, so a payment between 00:00 and 06:00 is about 6× more likely to be fraud (feature run below).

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

## First feature run (10% of D5 accounts, 2026-12-04)

`02_build_features.py --account-sample 0.1` took 4.3 minutes: 3.0M candidate payments (2.1M train, 0.9M eval) and 610 reported frauds. There were no duplicate rows.

**Lift** = fraud rate in a group ÷ overall fraud rate (0.029%). Lift 10 means "10× more likely than an average payment".

| Signal | Lift | Payments with it | Frauds |
|---|---|---|---|
| Screen sharing in the session | 419 | 296 | 36 |
| First session on this device | 199 | 1,762 | 102 |
| On a phone call | 96 | 2,016 | 56 |
| New payee added in the session | 95 | 7,877 | 217 |
| OTP login | 57 | 6,507 | 107 |
| RTGS channel | 16 | 9,122 | 42 |
| Device re-bound after MPIN reset | 13 | 21,543 | 83 |
| Payment drains the balance (<10% left) | 12 | 16,417 | 57 |
| SIM re-binding | 9 | 11,971 | 31 |
| Any app session | 8 | 119,249 | 289 |
| Night (00:00–06:00) | 6 | 57,243 | 103 |
| Device bound in the last 66 days | 6 | 112,076 | 196 |
| IMPS channel | 5 | 72,439 | 99 |
| Payee seen ≤ 3 times before at this bank | 4.4 | 412,290 | 530 |

**Every fraud went to an individual.** Merchant, cash and bank counterparties received 0 of 610 frauds. **Decision:** payments to those counterparties get the lowest score. This leaves about 35% of transfers to rank.

**A young relationship is risky.** Payments to a payee first paid less than 88 days ago carry 224 of the frauds that went to known payees. Older relationships carry almost none.

**What did not work:**
- **Payee registry:** only 4.5% of payments matched (`cp_identifier` ≠ `payee_identifier`), so UPI ID age and daily payers are empty. The negative registry matched nothing. `03_inspect_ids.py` looks for the right link.
- **Complaints:** 47 matched, all already reported frauds, so they add no new labels.
- **Mobile number change:** too few cases to show a pattern.
- **Weak or uneven:** customer age, account age and language. Kannada speakers had only 4 frauds, which is too few to read anything into.

**Fixed after this run:**
- `share_of_balance` and `drains_balance` are now empty when the account was already overdrawn. Before, they produced negative shares.
- Lift report bins now merge repeated values (no more several "0 to 0" bins).

## How payees are written (from `03_inspect_ids.py`)

| Where | Example | Meaning |
|---|---|---|
| Transactions, shops | `ROYAL BITES` | Shop name |
| Transactions, UPI to a person | `**83403@pst` | UPI ID hidden: `**` + last 5 letters + `@handle` |
| Transactions, IMPS/NEFT/RTGS | `KNKX08SY9L2/XXXX5250` | Bank code + last 4 digits of the account |
| Transactions, Meridian IMPS/NEFT/RTGS | *(empty)* | No payee recorded |
| D3 payee registry | `zubairsyed83403@pst` | Full UPI ID (blank for account payees) |
| D3 negative registry | `shoaibrahman5928@sahyadri` | Full UPI ID of a reported account |
| D3 network | `PAY_7A4WSVJVHC`, month `8` | Payee id + month number (1 = Apr 2024) and monthly total |

**Why the first try failed:** the transactions hide the ID, so nothing matched the full IDs. The 5% "matches" were empty IDs matching empty IDs.

**The fix** (`features.build_payee_links`):
1. **Network route:** match account + month + monthly amount to the network table. This gives the payee id for UPI *and* bank transfers. The month numbering is detected automatically.
2. **Hidden-ID route:** hide each full UPI ID in the registry the same way (`zubairsyed83403@pst` → `**83403@pst`) and match. A match is kept only when the hidden ID points to exactly one payee at that bank.
3. **Empty payee IDs now mean "unknown".** Before, all of Meridian's empty IDs counted as one person, so most of its bank transfers looked like "repeat payee".

New payee features once linked: `payee_vpa_age_days` (UPI ID age), `payee_bank_age_days` (first time anyone at the bank paid them), daily distinct payers (from the full data, not the 15% sample), and the negative list (by payee id or hidden ID).

## Full-size run: disk space

The first full D5 run with payee linking stopped at the last step: `OutOfMemoryException ... max_temp_directory_size` (8.4 GB). It was **disk**, not RAM. The work file kept 4 separate 36M-row feature tables plus link tables, and the final 30M-row join had to spill to a disk that was already nearly full (`/kaggle/working` is capped at about 20 GB).

**Fixes:**
- The rolling features are computed in two passes into one table (`roll1` → `roll`), so there is no 4-way join.
- Tables are dropped as soon as they are used.
- Daily-payer history is kept only for person payees, since shops received no fraud.
- The final table is a view. Training rows (frauds + 5% sample) are picked **before** the joins.
- The work file goes to `/tmp` on Kaggle, and the script prints free space at the start.

## Model results (D5, test months Apr–Jun 2025)

| | AP | Frauds caught in riskiest 0.1% | in riskiest 1% |
|---|---|---|---|
| Random guess | 0.0003 | 0.1% | 1% |
| Rules baseline | 0.26 | 37.5% | 58.8% |
| **Model (all clues)** | **0.56** | **76.1%** | **93.8%** |
| Model without app-session clues | 0.43 | 65.3% | 91.7% |

By bank, banks **without** app data scored AP 0.24 (Deccan Co-op) and 0.25 (Swift Payments). Banks **with** app data scored 0.60–0.62.

Removing the leaky `sess_events_count` raised AP from 0.546 to 0.562, and the model now needs 291 rounds instead of 1,824.

**Reasons on reported frauds** (`05_explain.py`, training months, 6,154 frauds):

| Reason | Share of frauds |
|---|---|
| New payee (never paid, or first paid in the last 90 days) | 93% |
| Receiver barely paid by anyone at the bank | 91% |
| New payee added just before paying | 37% |
| Amount far above usual | 13% |
| Repeat payments to the same person within 24h | 8% |
| Receiver's UPI ID created recently | 8% |
| Screen sharing | 7% |

Only 64 frauds (1%) got no reason we could show.

## Leakage rules we follow

- Features use only rows with a timestamp strictly before the payment. Same-second payments do not see each other, and for Meridian (date only) the same day is excluded.
- Snapshot fields (account status, lien amount, KYC risk rating, S5 FRI tier and complaint counts) are as of the data cut and are not used for earlier payments.
- `report_date` is a label field, never a feature.
- S5 clues use only calls and SMS strictly before the payment, and are empty for date-only (Meridian) payments. The S5-to-txn link is never a clue, since it marks the scam payment itself. The FRI tier is used only through numbers that called before the payment; if S5 gives no date for when a number was tiered, the tier may include later knowledge, so compare 04's AP with and without S5.
- Session `events_count` covers the whole session, including after the payment. It was the 3rd most used clue (6.8%) in the first model, so it is now excluded from the model (`model.NOT_FEATURES`).
