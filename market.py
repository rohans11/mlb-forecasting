import numpy as np

def _sig(x):  return 1.0 / (1.0 + np.exp(-x))
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def implied_to_decimal(implied):
    return 1.0 / np.clip(implied, 1e-6, 1 - 1e-6)

# Build a market price from the true prob: implied = noisy true, then margin (overround) added. (3)
def make_market(true_prob, cfg, rng, noise_logit):
    implied_fair = _sig(_logit(true_prob) + rng.normal(0, noise_logit, size=np.shape(true_prob)))
    implied_posted = implied_fair * (1.0 + cfg.overround)        # bookmaker margin / overround
    return implied_to_decimal(implied_posted)

# Closing price is sharper (less noise) -> the CLV benchmark. (3)
def make_open_and_close(true_prob, cfg, rng):
    dec_open  = make_market(true_prob, cfg, rng, cfg.price_noise_open_logit)
    dec_close = make_market(true_prob, cfg, rng, cfg.price_noise_close_logit)
    return dec_open, dec_close

def clv(exec_decimal, close_decimal):
    # Closing-price value: >0 means a better price than the close (the key market-efficiency signal). (3)
    return exec_decimal / close_decimal - 1.0