import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

def _sig(x):  return 1.0 / (1.0 + np.exp(-x))
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

# Elo-style win probability (home perspective), 400-base logistic.
def elo_win_prob(home_elo, away_elo, hfa=55.0):
    return 1.0 / (1.0 + 10 ** (-((home_elo - away_elo + hfa) / 400.0)))

def generate_team_elo(rng, n_teams, spread=70.0, base=1500.0):
    return base + rng.normal(0, spread, n_teams)

# Imperfect forecast model: biased + noisy estimate of the true prob (synthetic fallback only).
def raw_model_prob(true_prob, cfg, rng):
    return _sig(_logit(true_prob) + cfg.model_bias_logit
                + rng.normal(0, cfg.model_noise_logit, size=np.shape(true_prob)))

class Calibrator:
    """Maps raw model probabilities -> calibrated probabilities."""
    def __init__(self, method="isotonic"):
        self.method = method
        self.model = None
    def fit(self, raw, outcome):
        raw = np.asarray(raw); outcome = np.asarray(outcome)
        if self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip").fit(raw, outcome)
        elif self.method == "platt":
            self.model = LogisticRegression().fit(_logit(raw).reshape(-1, 1), outcome)
        elif self.method == "none":
            self.model = None
        else:
            raise ValueError(self.method)
        return self
    def predict(self, raw):
        raw = np.asarray(raw)
        if self.method == "isotonic":
            return np.clip(self.model.predict(raw), 1e-6, 1 - 1e-6)
        if self.method == "platt":
            return self.model.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        return raw

def reliability_table(prob, outcome, n_bins=10):
    prob = np.asarray(prob); outcome = np.asarray(outcome)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({"lo": edges[b], "hi": edges[b + 1], "n": int(m.sum()),
                     "pred": float(prob[m].mean()), "actual": float(outcome[m].mean())})
    return rows

def scores(prob, outcome):
    return {"brier": brier_score_loss(outcome, prob),
            "log_loss": log_loss(outcome, np.clip(prob, 1e-6, 1 - 1e-6))}