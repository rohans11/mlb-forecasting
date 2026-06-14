import os
import re
import unicodedata
import numpy as np
import pandas as pd

def _sig(x):  return 1.0 / (1.0 + np.exp(-x))
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def _norm_name(name):
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"[.\-']", " ", s.lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()

# ---------------------------------------------------------------------------
# (1) Real results via MLB-StatsAPI (lazy import so the synthetic fallback runs offline).
# ---------------------------------------------------------------------------
def fetch_finals(year):
    import statsapi
    games = statsapi.schedule(start_date=f"01/01/{year}", end_date=f"12/31/{year}")
    rows = []
    for g in games:
        if g.get("game_type") != "R" or g.get("status") != "Final":
            continue
        hs, as_ = g.get("home_score"), g.get("away_score")
        if hs is None or as_ is None:
            continue
        rows.append({"date": g["game_date"], "season": year,
                     "home": g["home_name"], "away": g["away_name"],
                     "home_score": int(hs), "away_score": int(as_),
                     "home_win": int(hs > as_),
                     "home_pitcher": g.get("home_probable_pitcher", ""),
                     "away_pitcher": g.get("away_probable_pitcher", "")})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

# (1) Prior-season FIP -> per-start Elo adjustment, IP-shrunk, name-keyed. One bulk call/season.
def load_pitcher_elo_adj(cfg, season):
    try:
        from pybaseball import pitching_stats
        df = pitching_stats(season, season, qual=0)[["Name", "IP", "FIP"]].dropna()
    except Exception:
        return {}, 4.10
    if df.empty:
        return {}, 4.10
    league_fip = float(np.average(df["FIP"], weights=df["IP"]))
    table = {}
    for _, r in df.iterrows():
        ip = float(r["IP"])
        shrunk = (r["FIP"] * ip + league_fip * cfg.pitcher_shrink_ip) / (ip + cfg.pitcher_shrink_ip)
        elo = float(np.clip((league_fip - shrunk) * cfg.pitcher_fip_to_elo,
                            -cfg.pitcher_elo_cap, cfg.pitcher_elo_cap))
        table[_norm_name(r["Name"])] = elo
    return table, league_fip

# ---------------------------------------------------------------------------
# (1) Pitcher-adjusted Elo. Starter rating enters BOTH prediction and update,
#     so team strength isolates from starter quality (538 method).
# ---------------------------------------------------------------------------
class EloModel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.r = {}
        self.padj = {}             # season -> {norm_name: elo_adj}; lookups use PRIOR season (no look-ahead)
    def ensure_pitcher_table(self, season):
        if not self.cfg.use_pitcher_adj:
            return
        if (season - 1) not in self.padj:
            self.padj[season - 1], _ = load_pitcher_elo_adj(self.cfg, season - 1)
    def _get(self, t):
        return self.r.setdefault(t, self.cfg.elo_base)
    def _pa(self, season, name):
        if not self.cfg.use_pitcher_adj or season is None:
            return 0.0
        return self.padj.get(season - 1, {}).get(_norm_name(name), 0.0)
    def prob(self, home, away, season=None, hp="", ap=""):
        diff = (self._get(home) - self._get(away) + self.cfg.elo_home_adv
                + self._pa(season, hp) - self._pa(season, ap))
        return 1.0 / (1.0 + 10 ** (-diff / 400.0))
    def update(self, home, away, home_win, hs=None, as_=None, season=None, hp="", ap=""):
        p = self.prob(home, away, season, hp, ap)
        k = self.cfg.elo_k
        if self.cfg.elo_mov and hs is not None:
            margin = abs(hs - as_); ed = abs(self._get(home) - self._get(away))
            k *= np.log(margin + 1.0) * (2.2 / (ed * 0.001 + 2.2))
        d = k * (home_win - p)
        self.r[home] = self._get(home) + d
        self.r[away] = self._get(away) - d

# (1) Calibration data from REAL outcomes; out-of-time split; reports pitcher coverage.
def make_calibration_set(cfg):
    elo = EloModel(cfg)
    matched = total = 0

    def run_season(df, collect):
        nonlocal matched, total
        if len(df):
            elo.ensure_pitcher_table(df["season"].iloc[0])
        ps, os_ = [], []
        for _, g in df.iterrows():
            ps.append(elo.prob(g.home, g.away, g.season, g.home_pitcher, g.away_pitcher))
            os_.append(g.home_win)
            if cfg.use_pitcher_adj:
                total += 1
                if elo._pa(g.season, g.home_pitcher) != 0 or elo._pa(g.season, g.away_pitcher) != 0:
                    matched += 1
            elo.update(g.home, g.away, g.home_win, g.home_score, g.away_score,
                       g.season, g.home_pitcher, g.away_pitcher)
        return (np.array(ps), np.array(os_, float)) if collect else (None, None)

    tr_p, tr_o = [], []
    for yr in cfg.train_seasons:
        p, o = run_season(fetch_finals(yr), collect=True)
        tr_p.append(p); tr_o.append(o)
    va_p, va_o = run_season(fetch_finals(cfg.validate_season), collect=True)

    if cfg.use_pitcher_adj:
        cov = matched / total if total else 0.0
        print(f"  pitcher-adjustment coverage: {cov:.1%} of games had an identified starter with prior-season FIP")
        if cov < 0.5:
            print("  WARNING: low coverage -> pitcher effect is mostly inactive on this data "
                  "(historical schedules often omit probables; see README for the boxscore-based fix).")
    return np.concatenate(tr_p), np.concatenate(tr_o), va_p, va_o, elo

# ---------------------------------------------------------------------------
# (3) Real market-price loaders.
# ---------------------------------------------------------------------------
def load_odds_csv(path):
    return pd.read_csv(path)   # date,home,away,home_close_decimal,away_close_decimal[,*_open_decimal]

def fetch_odds_theoddsapi(cfg):
    import requests
    key = os.environ[cfg.odds_api_key_env]
    url = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"
    params = {"apiKey": key, "regions": "us", "markets": "h2h", "oddsFormat": "decimal"}
    data = requests.get(url, params=params, timeout=30).json()
    rows = []
    for game in data:
        home, away = game["home_team"], game["away_team"]
        for bk in game.get("bookmakers", []):
            price = {}
            for m in bk.get("markets", []):
                if m["key"] == "h2h":
                    price = {o["name"]: o["price"] for o in m["outcomes"]}
            if home in price and away in price:
                rows.append({"date": game.get("commence_time", "")[:10], "home": home, "away": away,
                             "home_close_decimal": price[home], "away_close_decimal": price[away]})
                break
    return pd.DataFrame(rows)

# Best-effort: attach probable starters to the slate via StatsAPI (reliable for upcoming games).
def attach_probables(slate, cfg):
    if not cfg.use_pitcher_adj or "date" not in slate.columns:
        slate["home_pitcher"] = ""; slate["away_pitcher"] = ""; return slate
    import statsapi
    hp, ap, cache = [], [], {}
    for _, g in slate.iterrows():
        d = str(g["date"])[:10]
        if d not in cache:
            try:
                cache[d] = {(x["home_name"], x["away_name"]):
                            (x.get("home_probable_pitcher", ""), x.get("away_probable_pitcher", ""))
                            for x in statsapi.schedule(date=f"{d[5:7]}/{d[8:10]}/{d[0:4]}")}
            except Exception:
                cache[d] = {}
        h, a = cache[d].get((g["home"], g["away"]), ("", ""))
        hp.append(h); ap.append(a)
    slate["home_pitcher"] = hp; slate["away_pitcher"] = ap
    return slate

# For each game, take the side with the larger modeled edge (uses both prices). (3)
def _pick_side(p_home, dh, da, oh=None, oa=None):
    eh = p_home * (dh - 1.0) - (1.0 - p_home)
    ea = (1.0 - p_home) * (da - 1.0) - p_home
    if ea > eh:
        return 1.0 - p_home, (oa if oa is not None else da), da
    return p_home, (oh if oh is not None else dh), dh

def build_canonical_season(cfg, elo, calibrator):
    if cfg.odds_source == "synthetic":
        return _synthetic_canonical(cfg, calibrator)

    slate = fetch_odds_theoddsapi(cfg) if cfg.odds_source == "theoddsapi" else load_odds_csv(cfg.odds_csv_path)
    slate = attach_probables(slate, cfg)
    if "date" in slate.columns and len(slate):
        elo.ensure_pitcher_table(int(str(slate["date"].iloc[0])[:4]))
    has_open = {"home_open_decimal", "away_open_decimal"}.issubset(slate.columns)

    p, dxe, dcl = [], [], []
    for _, g in slate.iterrows():
        season = int(str(g["date"])[:4]) if "date" in slate.columns else None
        raw = elo.prob(g["home"], g["away"], season, g.get("home_pitcher", ""), g.get("away_pitcher", ""))
        p_home = float(np.clip(calibrator.predict(np.array([raw]))[0], 1e-6, 1 - 1e-6))
        oh = float(g["home_open_decimal"]) if has_open else None
        oa = float(g["away_open_decimal"]) if has_open else None
        pi, exe, clo = _pick_side(p_home, float(g["home_close_decimal"]),
                                  float(g["away_close_decimal"]), oh, oa)
        p.append(pi); dxe.append(exe); dcl.append(clo)
    p = np.array(p)
    # No observable ground truth -> calibrated model IS the assumed truth, stress-tested by (4) edge uncertainty.
    return {"true_prob": p, "model_cal": p,
            "decimal_exec": np.array(dxe), "decimal_close": np.array(dcl)}

def _synthetic_canonical(cfg, calibrator):
    from probability import generate_team_elo, raw_model_prob
    from market import make_open_and_close
    rng = np.random.default_rng(cfg.seed + 1)
    elo = generate_team_elo(rng, cfg.n_teams)
    h = rng.integers(0, cfg.n_teams, cfg.games_per_season)
    a = (h + rng.integers(1, cfg.n_teams, cfg.games_per_season)) % cfg.n_teams
    true_prob = 1.0 / (1.0 + 10 ** (-((elo[h] - elo[a] + cfg.elo_home_adv) / 400.0)))
    model_cal = np.clip(calibrator.predict(raw_model_prob(true_prob, cfg, rng)), 1e-6, 1 - 1e-6)
    dec_open, dec_close = make_open_and_close(true_prob, cfg, rng)
    return {"true_prob": true_prob, "model_cal": model_cal,
            "decimal_exec": dec_open, "decimal_close": dec_close}