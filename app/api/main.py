from datetime import datetime
from zoneinfo import ZoneInfo
from uuid import uuid4
from threading import Lock
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from scorer import MODE, SCORED, score_payment

app = FastAPI(title='ClearFlag demo')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
payments = {}
lock = Lock()

def now():
    return datetime.now(ZoneInfo('Asia/Kolkata')).isoformat()

class Payment(BaseModel):
    payee: str = Field(min_length=1, max_length=120)
    amount: float = Field(gt=0, le=10000000)
    on_call: bool = False
    screen_sharing: bool = False
    new_device: bool = False
    otp_login: bool = False
    new_payee_in_session: bool = False
    first_time_payee: bool = False
    at_night: bool = False
    # preview signals: shown to the customer and bank. unknown_caller and sms_link are
    # scored when the loaded model was trained with S5 clues (see /health scored_signals)
    unknown_caller: bool = False    # call from an unknown number just before paying (S5)
    sms_link: bool = False          # SMS with a link just before paying (S5)
    scam_app_recent: bool = False   # Telegram / Reddit etc. opened recently (needs phone permission, future)

class Review(BaseModel):
    decision: Literal['approved','rejected']
    note: str = Field(min_length=1,max_length=300)

@app.get('/health')
def health():
    return {'ok': True, 'scorer': MODE, 'scored_signals': SCORED}

@app.post('/check-payment')
def check_payment(payment: Payment):
    score, decision, reasons = score_payment(payment)
    record = {**payment.model_dump(), 'txn_id': str(uuid4()), 'score': score, 'decision': decision, 'reasons': reasons, 'status': {'hold':'held','verify':'verification_required','allow':'allowed'}[decision], 'created_at': now(), 'note': '', 'scored_signals': SCORED}
    with lock:
        payments[record['txn_id']] = record
    return record.copy()

@app.get('/payments/held')
def held():
    with lock:
        return sorted([p.copy() for p in payments.values() if p['status']=='held'], key=lambda p:p['amount'], reverse=True)

@app.get('/payments/totals')
def totals():
    with lock:
        today = [p for p in payments.values() if p['created_at'][:10]==now()[:10] and p['decision']=='hold']
        return {'held_today':len(today),'approved':sum(p['status']=='approved' for p in today),'rejected':sum(p['status']=='rejected' for p in today)}

@app.get('/payments/{txn_id}')
def lookup(txn_id: str):
    with lock:
        if txn_id not in payments: raise HTTPException(404,'Payment not found')
        return payments[txn_id].copy()

@app.post('/payments/{txn_id}/review')
def review(txn_id: str, review: Review):
    with lock:
        p = payments.get(txn_id)
        if not p: raise HTTPException(404,'Payment not found')
        if p['status'] != 'held': raise HTTPException(409,'Payment is not awaiting review')
        if not review.note.strip(): raise HTTPException(422,'A note is required')
        p.update(status=review.decision,note=review.note,reviewed_at=now())
        return p.copy()
