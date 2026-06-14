import numpy as np
from allocation import kelly_fraction, flat_pnl
from market import clv

def _sig(x):  return 1.0 / (1.0 + np.exp(-x))
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

# Moving-block bootstrap: resample contiguous blocks to preserve autocorrelation. (2)
def block_bootstrap_indices(rng, n, block_len):
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, max(n - block_len, 1), n_blocks)
    idx = np.concatenate([np.arange(s, s + block_len) for s in starts])
    return np.clip(idx[:n], 0, n - 1)

def _apply_tax(final, start, tax):
    profit = final - start
    return start + profit * (1 - tax) if profit > 0 else final

def run_simulation(rng, cfg, canon):
    n = cfg.games_per_season
    tp  = canon["true_prob"]
    pm  = canon["model_cal"]
    dxe = canon["decimal_exec"]
    dcl = canon["decimal_close"]
    floor = cfg.starting_capital * cfg.ruin_frac

    flat_final  = np.empty(cfg.n_seasons)
    kelly_final = np.empty(cfg.n_seasons)
    season_clv  = np.empty(cfg.n_seasons)
    season_npos = np.empty(cfg.n_seasons)

    for s in range(cfg.n_seasons):
        idx = block_bootstrap_indices(rng, n, cfg.block_length)
        true_p = tp[idx]
        odds_x = dxe[idx]
        odds_c = dcl[idx]

        # (4) edge uncertainty: perturb the *estimate* in logit space each season
        p_model = _sig(_logit(pm[idx]) + rng.normal(0, cfg.edge_uncertainty_logit_sd, n))

        edge = p_model * (odds_x - 1.0) - (1.0 - p_model)
        active = edge > cfg.min_edge                      # take a position only when modeled edge clears the bar

        # (5) common random numbers: SAME outcomes feed both strategies
        u   = rng.random(n)
        win = u < true_p

        # ---- Kelly (multiplicative capital growth) ----
        f = kelly_fraction(p_model, odds_x, cfg.kelly_fraction, cfg.max_stake_frac) * active
        mult = np.where(win, 1.0 + f * (odds_x - 1.0) * (1 - cfg.commission), 1.0 - f)
        k_final = cfg.starting_capital * np.prod(mult)    # (6) commission baked into the win leg

        # ---- Flat (additive, absorbing ruin barrier) ----
        stake = cfg.starting_capital * cfg.flat_stake_frac
        pnl = flat_pnl(win, odds_x, stake, cfg.commission) * active
        cum = cfg.starting_capital + np.cumsum(pnl)
        ruined = cum <= floor
        if ruined.any():
            i = int(np.argmax(ruined)); cum[i:] = cum[i]
        f_final = cum[-1]

        kelly_final[s] = _apply_tax(k_final, cfg.starting_capital, cfg.tax_rate)
        flat_final[s]  = _apply_tax(f_final, cfg.starting_capital, cfg.tax_rate)

        npos = active.sum()
        season_npos[s] = npos
        season_clv[s]  = clv(odds_x[active], odds_c[active]).mean() if npos else 0.0

    return {"flat": flat_final, "kelly": kelly_final,
            "avg_clv": float(season_clv.mean()), "avg_positions": float(season_npos.mean())}