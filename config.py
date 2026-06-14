from dataclasses import dataclass

@dataclass
class Config:
    # ---- core ----
    n_seasons: int = 5_000
    games_per_season: int = 162
    n_teams: int = 30
    starting_capital: float = 10_000.0
    seed: int = 42
    ruin_frac: float = 0.01

    # ---- allocation (capital sizing under uncertainty) ----
    flat_stake_frac: float = 0.02
    kelly_fraction: float = 0.5
    max_stake_frac: float = 0.05
    min_edge: float = 0.01

    # ---- (1) calibration, validated out of time ----
    train_seasons: tuple = (2022, 2023)
    validate_season: int = 2024
    calib_method: str = "isotonic"

    # ---- (1) pitcher-adjusted Elo forecast model ----
    elo_base: float = 1500.0
    elo_k: float = 4.0
    elo_home_adv: float = 24.0
    elo_mov: bool = True
    use_pitcher_adj: bool = True
    pitcher_fip_to_elo: float = 15.0       # Elo points per run of FIP better than league (TUNE + validate)
    pitcher_elo_cap: float = 45.0
    pitcher_shrink_ip: float = 60.0

    # ---- (3) market price source ----
    odds_source: str = "synthetic"         # "csv" | "theoddsapi" | "synthetic"
    odds_csv_path: str = "mlb_odds.csv"
    odds_api_key_env: str = "ODDS_API_KEY"

    # ---- (4) edge uncertainty ----
    edge_uncertainty_logit_sd: float = 0.20

    # ---- (2) correlation ----
    block_length: int = 9

    # ---- (6) frictions ----
    commission: float = 0.0
    tax_rate: float = 0.0

    # ---- (5) convergence ----
    convergence_points: tuple = (250, 500, 1000, 2000, 5000)

    # ---- synthetic fallback only ----
    overround: float = 0.045               # bookmaker margin (overround) baked into synthetic prices
    model_bias_logit: float = 0.15
    model_noise_logit: float = 0.25
    price_noise_open_logit: float = 0.12
    price_noise_close_logit: float = 0.05
    calib_games: int = 6_000