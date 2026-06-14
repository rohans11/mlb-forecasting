import numpy as np

# Bootstrap MC standard error for ANY statistic (median, ruin, quantiles). (5)
def bootstrap_se(arr, stat_fn, B=300, rng=None):
    rng = rng or np.random.default_rng()
    n = len(arr)
    out = np.empty(B)
    for i in range(B):
        out[i] = stat_fn(arr[rng.integers(0, n, n)])
    return float(out.std(ddof=1))

def summarize(name, finals, cfg, rng):
    finals = np.asarray(finals)
    start = cfg.starting_capital
    ruin_fn   = lambda a: np.mean(a <= start * cfg.ruin_frac)
    median_fn = lambda a: np.median(a)
    return {
        "strategy": name,
        "median_final": float(np.median(finals)),
        "median_se": bootstrap_se(finals, median_fn, rng=rng),       # (5) MC-SE
        "mean_final": float(np.mean(finals)),
        "mean_se": float(np.std(finals, ddof=1) / np.sqrt(len(finals))),
        "p5": float(np.percentile(finals, 5)),
        "p95": float(np.percentile(finals, 95)),
        "prob_profit": float(np.mean(finals > start)),
        "risk_of_ruin": float(ruin_fn(finals)),
        "ruin_se": bootstrap_se(finals, ruin_fn, rng=rng),           # (5) MC-SE
        "geo_growth": float(np.exp(np.mean(np.log(np.clip(finals, 1e-9, None) / start))) - 1),
    }

# Paired comparison is far tighter thanks to common random numbers. (5)
def paired_difference(flat, kelly, rng):
    d = np.asarray(kelly) - np.asarray(flat)
    return {"mean_diff": float(d.mean()),
            "diff_se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "kelly_beats_flat": float(np.mean(d > 0))}

# Convergence: subsample at increasing n, watch the statistic ± MC-SE stabilize. (5)
def convergence(finals, cfg, rng):
    start = cfg.starting_capital
    ruin_fn = lambda a: np.mean(a <= start * cfg.ruin_frac)
    rows = []
    for n in cfg.convergence_points:
        if n > len(finals):
            continue
        sub = finals[:n]
        rows.append({"n": n, "risk_of_ruin": float(ruin_fn(sub)),
                     "ruin_se": bootstrap_se(sub, ruin_fn, B=200, rng=rng)})
    return rows

def print_block(title, d):
    print(f"\n=== {title} ===")
    for k, v in d.items():
        if k == "strategy":
            continue
        print(f"  {k:16s}: {v:,.4f}" if abs(v) < 1000 else f"  {k:16s}: {v:,.2f}")