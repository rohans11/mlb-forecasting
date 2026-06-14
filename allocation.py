import numpy as np

def flat_pnl(win, decimal_odds, stake, commission):
    gross = stake * (decimal_odds - 1.0) * (1.0 - commission)
    return np.where(win, gross, -stake)

# Vectorized fractional Kelly with a hard cap; never returns a negative allocation. (3)
def kelly_fraction(prob, decimal_odds, kelly_mult, max_frac):
    b = decimal_odds - 1.0
    f = (b * prob - (1.0 - prob)) / b
    f = np.clip(f, 0.0, None) * kelly_mult
    return np.minimum(f, max_frac)