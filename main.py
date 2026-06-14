import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import Config
from probability import Calibrator, reliability_table, scores
from data import make_calibration_set, build_canonical_season
from simulator import run_simulation
from analysis import summarize, paired_difference, convergence, print_block

def main():
    cfg = Config()
    rng = np.random.default_rng(cfg.seed)

    # ---- (1) calibration, validated OUT OF TIME on a held-out season ----
    tr_p, tr_o, va_p, va_o, elo = make_calibration_set(cfg)
    cal = Calibrator(cfg.calib_method).fit(tr_p, tr_o)
    print(f"CALIBRATION (train {cfg.train_seasons} -> validate {cfg.validate_season}, real outcomes)")
    print("  raw Elo   :", scores(va_p, va_o))
    print("  calibrated:", scores(cal.predict(va_p), va_o))
    print("\n  reliability (calibrated, validation season):")
    print(pd.DataFrame(reliability_table(cal.predict(va_p), va_o)).round(3).to_string(index=False))

    # ---- build the real slate (real probabilities + real market prices), then simulate ----
    canon = build_canonical_season(cfg, elo, cal)
    res = run_simulation(rng, cfg, canon)
    print(f"\nSlate size: {len(canon['true_prob'])}   "
          f"Avg CLV vs close: {res['avg_clv']:+.4f}   Avg positions/season: {res['avg_positions']:.0f}")

    flat_sum  = summarize("flat",  res["flat"],  cfg, rng)
    kelly_sum = summarize("kelly", res["kelly"], cfg, rng)
    print_block("FLAT",  flat_sum)
    print_block("KELLY", kelly_sum)
    print_block("PAIRED (kelly - flat, common random numbers)",
                paired_difference(res["flat"], res["kelly"], rng))

    print("\nCONVERGENCE — risk_of_ruin ± MC standard error vs n_seasons (Kelly):")
    print(pd.DataFrame(convergence(res["kelly"], cfg, rng)).round(5).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for strat in ("flat", "kelly"):
        d = res[strat]
        ax[0].hist(np.clip(d, 0, np.percentile(d, 99)), bins=60, alpha=0.5, label=strat)
    ax[0].axvline(cfg.starting_capital, ls="--", c="gray")
    ax[0].set(title="Final capital distribution", xlabel="Capital", ylabel="Freq"); ax[0].legend()

    qs = np.linspace(0.01, 0.99, 99)
    for strat in ("flat", "kelly"):
        ax[1].plot(qs, np.quantile(res[strat], qs), label=strat)
    ax[1].axhline(cfg.starting_capital, ls="--", c="gray")
    ax[1].set(title="Outcome quantiles", xlabel="Quantile", ylabel="Final capital")
    ax[1].set_yscale("log"); ax[1].legend()
    plt.tight_layout(); plt.savefig("results.png", dpi=120)
    print("\nSaved results.png")

if __name__ == "__main__":
    main()