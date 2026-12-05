"""Replace this function with a real model when ready."""
def score_payment(payment):
    signals = [(payment.screen_sharing,45,'screen_share'),(payment.on_call,30,'on_call'),(payment.new_device,25,'new_device'),(payment.new_payee_in_session,20,'new_payee'),(payment.otp_login,15,'otp_login'),(payment.first_time_payee,10,'first_payee'),(payment.amount > 20000,10,'large_amount')]
    active = sorted([(points, reason) for enabled, points, reason in signals if enabled], reverse=True)
    score = min(100, sum(points for points, _ in active))
    return score, 'hold' if score >= 70 else 'verify' if score >= 30 else 'allow', [reason for _, reason in active[:3]]
