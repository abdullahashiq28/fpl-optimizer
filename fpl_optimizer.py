"""
Fantasy Premier League Team Optimizer
=======================================
Pulls LIVE data from the official FPL API (no API key required),
predicts each player's next gameweek score using a Gradient Boosting
Regressor, then builds the optimal 15-player squad using Integer
Linear Programming.

Libraries : requests, pandas, numpy, scikit-learn, pulp, matplotlib, seaborn

Install   : pip install requests pandas numpy scikit-learn pulp matplotlib seaborn

Run       : python fpl_optimizer.py

API docs  : https://fantasy.premierleague.com/api/bootstrap-static/
            https://fantasy.premierleague.com/api/element-summary/{player_id}/
"""

import time
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pulp
import warnings
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# 1.  FPL API — FETCH LIVE DATA
# ─────────────────────────────────────────────────────────────

BASE_URL = "https://fantasy.premierleague.com/api/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def fetch_bootstrap():
    """
    Pull the main FPL dataset — all players, teams, and gameweek info.
    This single endpoint contains everything needed to build the model.
    """
    print("   Fetching bootstrap data from FPL API …")
    r = requests.get(BASE_URL + "bootstrap-static/", headers=HEADERS, timeout=15)
    r.raise_for_status()
    data = r.json()
    print(f"   OK — {len(data['elements'])} players, "
          f"{len(data['teams'])} teams, "
          f"{len(data['events'])} gameweeks")
    return data


def fetch_player_history(player_id, retries=3, delay=0.3):
    """
    Pull per-gameweek history for one player.
    Includes actual points, minutes, xG, xA, etc.
    """
    url = BASE_URL + f"element-summary/{player_id}/"
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            r.raise_for_status()
            return r.json().get("history", [])
        except Exception:
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
    return []


def build_player_df(bootstrap):
    """
    Flatten the bootstrap elements into a clean player DataFrame.
    Maps position codes and team IDs to human-readable names.
    """
    position_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
    team_map     = {t["id"]: t["name"] for t in bootstrap["teams"]}

    players = []
    for p in bootstrap["elements"]:
        players.append({
            "player_id"        : p["id"],
            "name"             : p["web_name"],
            "full_name"        : f"{p['first_name']} {p['second_name']}",
            "position"         : position_map[p["element_type"]],
            "team"             : team_map[p["team"]],
            "team_id"          : p["team"],
            "price"            : p["now_cost"] / 10,          # FPL stores as integer ×10
            "total_pts"        : p["total_points"],
            "pts_per_game"     : float(p["points_per_game"] or 0),
            "selected_pct"     : float(p["selected_by_percent"] or 0),
            "form"             : float(p["form"] or 0),
            "minutes"          : p["minutes"],
            "goals"            : p["goals_scored"],
            "assists"          : p["assists"],
            "clean_sheets"     : p["clean_sheets"],
            "xg"               : float(p.get("expected_goals", 0) or 0),
            "xa"               : float(p.get("expected_assists", 0) or 0),
            "xgi"              : float(p.get("expected_goal_involvements", 0) or 0),
            "xgc"              : float(p.get("expected_goals_conceded", 0) or 0),
            "bonus"            : p["bonus"],
            "bps"              : p["bps"],
            "influence"        : float(p["influence"] or 0),
            "creativity"       : float(p["creativity"] or 0),
            "threat"           : float(p["threat"] or 0),
            "ict_index"        : float(p["ict_index"] or 0),
            "games_played"     : max(1, p["minutes"] // 60),  # rough games estimate
            "status"           : p["status"],                 # a=available, i=injured, s=suspended
            "chance_of_play"   : p.get("chance_of_playing_next_round", 100) or 100,
        })

    df = pd.DataFrame(players)

    # Only keep available / conditionally available players
    df = df[df["status"].isin(["a", "d"])].copy()
    df = df[df["chance_of_play"] >= 50].copy()

    return df.reset_index(drop=True)


def fetch_all_histories(player_ids, sample_size=None):
    """
    Fetch per-GW history for every player.
    Use sample_size to limit API calls during testing (None = all players).
    """
    if sample_size:
        player_ids = player_ids[:sample_size]

    all_records = []
    total = len(player_ids)
    for i, pid in enumerate(player_ids):
        if i % 50 == 0:
            print(f"   Fetching histories … {i}/{total}")
        history = fetch_player_history(pid)
        for gw in history:
            all_records.append({
                "player_id"     : pid,
                "gameweek"      : gw["round"],
                "opp_team_id"   : gw["opponent_team"],
                "was_home"      : gw["was_home"],
                "minutes"       : gw["minutes"],
                "goals"         : gw["goals_scored"],
                "assists"       : gw["assists"],
                "clean_sheet"   : gw["clean_sheets"],
                "bonus"         : gw["bonus"],
                "fantasy_pts"   : gw["total_points"],
                "xg"            : float(gw.get("expected_goals", 0) or 0),
                "xa"            : float(gw.get("expected_assists", 0) or 0),
                "xgi"           : float(gw.get("expected_goal_involvements", 0) or 0),
                "xgc"           : float(gw.get("expected_goals_conceded", 0) or 0),
                "bps"           : gw["bps"],
                "influence"     : float(gw.get("influence", 0) or 0),
                "creativity"    : float(gw.get("creativity", 0) or 0),
                "threat"        : float(gw.get("threat", 0) or 0),
            })
        time.sleep(0.05)   # be polite to the FPL API

    return pd.DataFrame(all_records)


def build_fixture_difficulty(bootstrap):
    """
    Build a team-level average opponent difficulty rating from
    the FPL fixtures endpoint.
    """
    print("   Fetching fixture data …")
    r = requests.get(BASE_URL + "fixtures/", headers=HEADERS, timeout=15)
    r.raise_for_status()
    fixtures = r.json()

    difficulties = {}
    for f in fixtures:
        if f.get("finished"):
            h, a = f["team_h"], f["team_a"]
            hd, ad = f["team_h_difficulty"], f["team_a_difficulty"]
            difficulties.setdefault(h, []).append(hd)
            difficulties.setdefault(a, []).append(ad)

    return {tid: round(np.mean(vals), 2) for tid, vals in difficulties.items()}


# ─────────────────────────────────────────────────────────────
# 2.  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

def engineer_features(history_df, players_df, difficulty_map, lookback=5):
    """
    For each player-gameweek row, compute rolling features
    over the previous `lookback` gameweeks.
    These become the ML model inputs.
    """
    df = history_df.sort_values(["player_id", "gameweek"]).copy()
    grp = df.groupby("player_id")

    # Rolling averages — form over last N gameweeks
    for col in ["fantasy_pts", "xg", "xa", "xgi", "xgc", "minutes",
                "clean_sheet", "bonus", "bps", "influence", "creativity", "threat"]:
        df[f"avg_{col}_{lookback}gw"] = (
            grp[col].transform(
                lambda x: x.shift(1).rolling(lookback, min_periods=2).mean()
            )
        )
        df[f"avg_{col}_3gw"] = (
            grp[col].transform(
                lambda x: x.shift(1).rolling(3, min_periods=1).mean()
            )
        )

    # Per-90 efficiency metrics
    mins90 = df["minutes"].replace(0, np.nan) / 90
    df["xg_per90"]  = df["xg"]  / mins90
    df["xa_per90"]  = df["xa"]  / mins90
    df["xgi_per90"] = df["xgi"] / mins90

    df["rolling_xg_per90"] = (
        grp["xg_per90"].transform(
            lambda x: x.shift(1).rolling(lookback, min_periods=2).mean()
        )
    )
    df["rolling_xa_per90"] = (
        grp["xa_per90"].transform(
            lambda x: x.shift(1).rolling(lookback, min_periods=2).mean()
        )
    )
    df["rolling_xgi_per90"] = (
        grp["xgi_per90"].transform(
            lambda x: x.shift(1).rolling(lookback, min_periods=2).mean()
        )
    )

    # Opponent difficulty from fixture map
    df["opp_difficulty"] = df["opp_team_id"].map(difficulty_map).fillna(3.0)

    # Home advantage flag
    df["home_bonus"] = df["was_home"].astype(int)

    # Merge player static features
    df = df.merge(
        players_df[["player_id", "position", "team_id", "price",
                    "ict_index", "selected_pct"]],
        on="player_id", how="left"
    )

    # Position dummies
    df = pd.get_dummies(df, columns=["position"], drop_first=False)
    for pos in ["position_GKP", "position_DEF", "position_MID", "position_FWD"]:
        if pos not in df.columns:
            df[pos] = 0

    return df.dropna(subset=[f"avg_fantasy_pts_{lookback}gw"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 3.  TRAIN MODEL
# ─────────────────────────────────────────────────────────────

FEATURE_COLS = [
    f"avg_fantasy_pts_5gw", f"avg_fantasy_pts_3gw",
    f"avg_xg_5gw",  f"avg_xa_5gw",  f"avg_xgi_5gw",
    f"avg_minutes_5gw", f"avg_clean_sheet_5gw",
    f"avg_bonus_5gw", f"avg_influence_5gw",
    f"avg_creativity_5gw", f"avg_threat_5gw",
    "rolling_xg_per90", "rolling_xa_per90", "rolling_xgi_per90",
    "opp_difficulty", "home_bonus",
    "price", "ict_index", "selected_pct",
    "position_GKP", "position_DEF", "position_MID", "position_FWD",
]
TARGET_COL = "fantasy_pts"


def train_model(features_df):
    """
    Train a GBR pipeline. Hold out the last 4 gameweeks as a test set.
    Evaluate with 5-fold CV on the training portion.
    """
    max_gw    = features_df["gameweek"].max()
    train_df  = features_df[features_df["gameweek"] <= max_gw - 4]
    test_df   = features_df[features_df["gameweek"] >  max_gw - 4]

    # Ensure all feature columns exist
    for col in FEATURE_COLS:
        if col not in train_df.columns:
            train_df[col] = 0
            test_df[col]  = 0

    X_train = train_df[FEATURE_COLS].fillna(0).values
    y_train = train_df[TARGET_COL].values
    X_test  = test_df[FEATURE_COLS].fillna(0).values
    y_test  = test_df[TARGET_COL].values

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("gbr", GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.8,
            min_samples_leaf=10,
            random_state=42,
        ))
    ])

    cv      = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_maes = -cross_val_score(model, X_train, y_train,
                               cv=cv, scoring="neg_mean_absolute_error")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "cv_mae_mean" : round(float(cv_maes.mean()), 3),
        "cv_mae_std"  : round(float(cv_maes.std()),  3),
        "test_mae"    : round(mean_absolute_error(y_test, y_pred), 3),
        "test_r2"     : round(r2_score(y_test, y_pred), 3),
    }

    print("\n── Model Evaluation ─────────────────────────────")
    print(f"   CV MAE (5-fold)  : {metrics['cv_mae_mean']} ± {metrics['cv_mae_std']}")
    print(f"   Test MAE         : {metrics['test_mae']}")
    print(f"   Test R²          : {metrics['test_r2']}")
    print("─────────────────────────────────────────────────\n")

    return model, test_df, y_pred, metrics


# ─────────────────────────────────────────────────────────────
# 4.  PREDICT NEXT GAMEWEEK
# ─────────────────────────────────────────────────────────────

def predict_next_gw(model, features_df, players_df):
    """
    For each player, take their most recent gameweek row as the
    feature vector and predict their upcoming score.
    """
    latest = (
        features_df
        .sort_values("gameweek")
        .groupby("player_id")
        .last()
        .reset_index()
    )

    for col in FEATURE_COLS:
        if col not in latest.columns:
            latest[col] = 0

    X = latest[FEATURE_COLS].fillna(0).values
    latest["predicted_pts"] = np.maximum(0, model.predict(X)).round(2)

    # Decode position from dummies
    def decode_pos(row):
        for pos in ["GKP", "DEF", "MID", "FWD"]:
            if row.get(f"position_{pos}", 0) == 1:
                return pos
        return "MID"

    latest["position"] = latest.apply(decode_pos, axis=1)

    result = latest.merge(
        players_df[["player_id", "name", "full_name", "team", "price", "team_id"]],
        on="player_id", how="left",
        suffixes=("", "_static")
    )
    if "price_static" in result.columns:
        result["price"] = result["price_static"]

    return result[["player_id", "name", "full_name", "team", "team_id",
                   "position", "price", "predicted_pts"]]


# ─────────────────────────────────────────────────────────────
# 5.  LINEAR PROGRAMMING OPTIMIZER
# ─────────────────────────────────────────────────────────────

BUDGET         = 100.0
SQUAD_SIZE     = 15
POSITION_SLOTS = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
MAX_PER_TEAM   = 3


def optimize_squad(predictions_df):
    """
    Integer LP — select 15 players maximising predicted points
    subject to FPL rules: budget, position slots, max 3 per club.
    """
    df = predictions_df.copy().reset_index(drop=True)
    n  = len(df)

    prob = pulp.LpProblem("FPL_Optimizer", pulp.LpMaximize)
    x    = [pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(n)]

    # Objective
    prob += pulp.lpSum(df.loc[i, "predicted_pts"] * x[i] for i in range(n))

    # Budget
    prob += pulp.lpSum(df.loc[i, "price"] * x[i] for i in range(n)) <= BUDGET

    # Squad size
    prob += pulp.lpSum(x) == SQUAD_SIZE

    # Position constraints
    for pos, slots in POSITION_SLOTS.items():
        idx = [i for i in range(n) if df.loc[i, "position"] == pos]
        prob += pulp.lpSum(x[i] for i in idx) == slots

    # Max 3 players per real Premier League club
    for team_id in df["team_id"].unique():
        idx = [i for i in range(n) if df.loc[i, "team_id"] == team_id]
        prob += pulp.lpSum(x[i] for i in idx) <= MAX_PER_TEAM

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    mask     = [pulp.value(x[i]) == 1 for i in range(n)]
    selected = df[mask].copy()
    selected = selected.sort_values(
        ["position", "predicted_pts"],
        ascending=[True, False]
    )
    return selected


def pick_starting_xi(squad_df):
    """Pick the best valid XI from the 15-man squad."""
    formations = [
        {"GKP": 1, "DEF": 4, "MID": 4, "FWD": 2},
        {"GKP": 1, "DEF": 4, "MID": 3, "FWD": 3},
        {"GKP": 1, "DEF": 3, "MID": 5, "FWD": 2},
        {"GKP": 1, "DEF": 3, "MID": 4, "FWD": 3},
        {"GKP": 1, "DEF": 5, "MID": 3, "FWD": 2},
        {"GKP": 1, "DEF": 5, "MID": 4, "FWD": 1},
    ]

    best_xi, best_pts, best_formation = None, -1, None

    for formation in formations:
        xi_parts = []
        for pos, slots in formation.items():
            pool = squad_df[squad_df["position"] == pos].nlargest(slots, "predicted_pts")
            xi_parts.append(pool)
        xi    = pd.concat(xi_parts)
        total = xi["predicted_pts"].sum()
        if total > best_pts:
            best_pts       = total
            best_xi        = xi
            best_formation = formation

    bench = squad_df[~squad_df["player_id"].isin(best_xi["player_id"])]

    print(f"   Formation : {best_formation['DEF']}-"
          f"{best_formation['MID']}-{best_formation['FWD']}")
    print(f"   Projected XI pts : {best_pts:.1f}")

    return best_xi, bench, best_formation


# ─────────────────────────────────────────────────────────────
# 6.  VISUALISATION DASHBOARD
# ─────────────────────────────────────────────────────────────

def plot_dashboard(features_df, test_df, y_pred, squad_df,
                   xi_df, bench_df, metrics, players_df):
    """
    4-panel dashboard:
      A  Predicted vs Actual scatter
      B  Top-10 feature importances
      C  Optimal squad — predicted pts bar chart
      D  Value map — pts per £m by position
    """
    sns.set_theme(style="whitegrid", palette="muted", font_scale=0.95)
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        "Fantasy Premier League Optimizer — Dashboard",
        fontsize=16, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.32)

    # ── A. Predicted vs Actual ──
    ax1 = fig.add_subplot(gs[0, 0])
    y_actual = test_df[TARGET_COL].values
    ax1.scatter(y_actual, y_pred, alpha=0.30, s=15,
                color="#4C72B0", edgecolors="none")
    mn = min(y_actual.min(), y_pred.min())
    mx = max(y_actual.max(), y_pred.max())
    ax1.plot([mn, mx], [mn, mx], "r--", lw=1.2, label="Perfect prediction")
    ax1.set_xlabel("Actual FPL points")
    ax1.set_ylabel("Predicted FPL points")
    ax1.set_title(
        f"Model accuracy  |  MAE {metrics['test_mae']}  R² {metrics['test_r2']}",
        fontsize=11
    )
    ax1.legend(fontsize=9)

    # ── B. Feature importances ──
    ax2 = fig.add_subplot(gs[0, 1])
    gbr_step = model.named_steps.get("gbr")
    if gbr_step and hasattr(gbr_step, "feature_importances_"):
        clean = {
            "avg_fantasy_pts_5gw"  : "Avg pts (5GW)",
            "avg_fantasy_pts_3gw"  : "Avg pts (3GW)",
            "avg_xg_5gw"           : "Avg xG (5GW)",
            "avg_xa_5gw"           : "Avg xA (5GW)",
            "avg_xgi_5gw"          : "Avg xGI (5GW)",
            "avg_minutes_5gw"      : "Avg minutes (5GW)",
            "avg_clean_sheet_5gw"  : "Clean sheet rate",
            "avg_bonus_5gw"        : "Avg bonus pts",
            "avg_influence_5gw"    : "Avg influence",
            "avg_creativity_5gw"   : "Avg creativity",
            "avg_threat_5gw"       : "Avg threat",
            "rolling_xg_per90"     : "xG per 90",
            "rolling_xa_per90"     : "xA per 90",
            "rolling_xgi_per90"    : "xGI per 90",
            "opp_difficulty"       : "Opp difficulty",
            "home_bonus"           : "Home advantage",
            "price"                : "Price (£m)",
            "ict_index"            : "ICT index",
            "selected_pct"         : "Ownership %",
            "position_GKP"         : "Position: GKP",
            "position_DEF"         : "Position: DEF",
            "position_MID"         : "Position: MID",
            "position_FWD"         : "Position: FWD",
        }
        imp_df = (
            pd.DataFrame({
                "feature"   : FEATURE_COLS,
                "importance": gbr_step.feature_importances_
            })
            .sort_values("importance", ascending=True)
            .tail(10)
        )
        imp_df["feature"] = imp_df["feature"].map(clean).fillna(imp_df["feature"])
        ax2.barh(imp_df["feature"], imp_df["importance"], color="#4C72B0")
        ax2.set_xlabel("Feature importance")
        ax2.set_title("Top 10 predictive features", fontsize=11)

    # ── C. Optimal squad bar chart ──
    ax3 = fig.add_subplot(gs[1, 0])
    squad_plot = squad_df.copy()
    squad_plot["in_xi"] = squad_plot["player_id"].isin(xi_df["player_id"])
    pos_order  = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
    squad_plot["pos_ord"] = squad_plot["position"].map(pos_order)
    squad_plot = squad_plot.sort_values(
        ["pos_ord", "predicted_pts"], ascending=[True, False]
    )
    colors = ["#2ecc71" if xi else "#bdc3c7" for xi in squad_plot["in_xi"]]
    bars   = ax3.barh(squad_plot["name"], squad_plot["predicted_pts"], color=colors)
    ax3.set_xlabel("Predicted FPL points")
    ax3.set_title("Optimal squad  (green = starting XI)", fontsize=11)
    ax3.invert_yaxis()
    for bar, row in zip(bars, squad_plot.itertuples()):
        ax3.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"£{row.price}m", va="center", fontsize=7.5, color="#555"
        )

    # ── D. Value map ──
    ax4 = fig.add_subplot(gs[1, 1])
    latest_form = (
        features_df
        .sort_values("gameweek")
        .groupby("player_id")["avg_fantasy_pts_5gw"]
        .last()
        .reset_index()
        .rename(columns={"avg_fantasy_pts_5gw": "form"})
    )
    value_df = latest_form.merge(
        players_df[["player_id", "position", "price", "name"]],
        on="player_id"
    )
    value_df["value"] = value_df["form"] / value_df["price"].replace(0, np.nan)
    top_val = value_df.nlargest(40, "value")

    pos_colors = {
        "GKP": "#e74c3c", "DEF": "#3498db",
        "MID": "#2ecc71", "FWD": "#f39c12"
    }
    for pos, grp in top_val.groupby("position"):
        ax4.scatter(
            grp["price"], grp["form"],
            label=pos, color=pos_colors.get(pos, "#999"),
            s=55, alpha=0.85, edgecolors="white", linewidths=0.5
        )
        # Label the top 3 value players per position
        for _, row in grp.nlargest(3, "value").iterrows():
            ax4.annotate(
                row["name"],
                (row["price"], row["form"]),
                textcoords="offset points",
                xytext=(4, 2),
                fontsize=6.5, color="#333"
            )

    ax4.set_xlabel("Price (£m)")
    ax4.set_ylabel("Avg FPL pts — last 5 GW")
    ax4.set_title("Value map — pts per £m (top 40)", fontsize=11)
    ax4.legend(title="Position", fontsize=9)

    plt.savefig("fpl_optimizer_dashboard.png", dpi=150, bbox_inches="tight")
    print("   Dashboard saved → fpl_optimizer_dashboard.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── 1. Fetch live FPL data ──────────────────────────────
    print("\n── Step 1/5  Fetching live FPL data …")
    bootstrap   = fetch_bootstrap()
    players_df  = build_player_df(bootstrap)
    diff_map    = build_fixture_difficulty(bootstrap)
    print(f"   {len(players_df)} available players loaded")

    # ── 2. Fetch per-GW histories ───────────────────────────
    # NOTE: fetching all ~600 players takes ~3 min due to API rate limiting.
    # Set sample_size=100 for a quick test run, None for full dataset.
    print("\n── Step 2/5  Fetching player gameweek histories …")
    print("   (This takes ~3 minutes for all players — set sample_size=100 to test faster)")
    history_df = fetch_all_histories(
        players_df["player_id"].tolist(),
        sample_size=None        # ← change to 100 for a quick test
    )
    print(f"   {len(history_df)} player-gameweek records fetched")

    # ── 3. Feature engineering ──────────────────────────────
    print("\n── Step 3/5  Engineering features …")
    features_df = engineer_features(history_df, players_df, diff_map, lookback=5)
    print(f"   Feature matrix: {features_df.shape}")

    # ── 4. Train model ──────────────────────────────────────
    print("\n── Step 4/5  Training Gradient Boosting model …")
    model, test_df, y_pred, metrics = train_model(features_df)

    # ── 5. Predict & optimise ───────────────────────────────
    print("\n── Step 5/5  Predicting next GW & optimising squad …")
    predictions_df = predict_next_gw(model, features_df, players_df)
    squad_df       = optimize_squad(predictions_df)
    xi_df, bench_df, formation = pick_starting_xi(squad_df)

    # ── Print results ───────────────────────────────────────
    print("\n── Optimal Starting XI ──────────────────────────────")
    for pos in ["GKP", "DEF", "MID", "FWD"]:
        for _, row in xi_df[xi_df["position"] == pos].iterrows():
            print(f"   {pos:3s}  {row['name']:20s} ({row['team']:20s})"
                  f"  £{row['price']:.1f}m  {row['predicted_pts']:.1f} pts")

    print("\n── Bench ─────────────────────────────────────────────")
    for _, row in bench_df.iterrows():
        print(f"   {row['position']:3s}  {row['name']:20s} ({row['team']:20s})"
              f"  £{row['price']:.1f}m  {row['predicted_pts']:.1f} pts")

    cost = squad_df["price"].sum()
    print(f"\n   Total cost       : £{cost:.1f}m / £{BUDGET:.1f}m")
    print(f"   Budget remaining : £{BUDGET - cost:.1f}m")

    # ── Dashboard ───────────────────────────────────────────
    print("\n── Plotting dashboard …")
    plot_dashboard(
        features_df, test_df, y_pred,
        squad_df, xi_df, bench_df, metrics, players_df
    )

    print("\nDone.")
