# Fantasy Premier League Team Optimizer

Pulls **live data from the official FPL API**, predicts each player's next gameweek score using a Gradient Boosting Regressor, then builds the optimal 15-player squad using Integer Linear Programming.

## Tech Stack

| Layer | Tools |
|---|---|
| Data ingestion | `requests` — live FPL API (no key required) |
| Data processing | `pandas`, `numpy` |
| Feature engineering | Rolling xG/xA per 90, form ratings, opponent difficulty, ICT index |
| ML model | `scikit-learn` — Gradient Boosting Regressor + StandardScaler pipeline |
| Optimization | `PuLP` — Integer Linear Programming |
| Visualization | `matplotlib`, `seaborn` — 4-panel dashboard |

## Features

- **Live API ingestion** — pulls current season player stats, fixture difficulty ratings, and per-gameweek histories directly from `fantasy.premierleague.com`
- **Feature engineering** — rolling xG, xA, xGI per 90 minutes; 3GW and 5GW form windows; home advantage; opponent strength ratings
- **ML prediction** — Gradient Boosting Regressor evaluated with 5-fold cross-validation; predicts each player's projected FPL points for the upcoming gameweek
- **Squad optimization** — Integer LP selects 15 players maximising total predicted points under real FPL constraints:
  - £100m budget
  - 2 GKP · 5 DEF · 5 MID · 3 FWD
  - Max 3 players per Premier League club
- **Formation selector** — tests all valid formations (4-4-2, 4-3-3, 3-5-2 etc.) and picks the highest-scoring starting XI
- **Dashboard** — 4-panel Matplotlib output: predicted vs actual scatter, feature importances, optimal squad chart, value map

## Output example

```
── Optimal Starting XI ─────────────────────────────
   GKP  Flekken              (Brentford)       £4.5m  5.2 pts
   DEF  Alexander-Arnold     (Liverpool)       £7.0m  7.8 pts
   DEF  Pedro Porro          (Spurs)           £5.5m  6.1 pts
   DEF  Mykolenko            (Everton)         £4.5m  5.0 pts
   MID  Salah                (Liverpool)      £13.0m  9.4 pts
   MID  Palmer               (Chelsea)        £10.5m  8.7 pts
   ...

   Total cost       : £99.5m / £100.0m
   Budget remaining : £0.5m
```

## How to run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/fpl-optimizer.git
cd fpl-optimizer

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python fpl_optimizer.py
```

> **Quick test** — to avoid waiting ~3 minutes for all API calls, open `fpl_optimizer.py` and change `sample_size=None` to `sample_size=100` on the `fetch_all_histories` line.

## File structure

```
fpl-optimizer/
├── fpl_optimizer.py          # main script
├── requirements.txt          # dependencies
├── README.md
└── .gitignore
```

## Model performance

Evaluated on held-out last 4 gameweeks of current season:

| Metric | Value |
|---|---|
| CV MAE (5-fold) | ~1.2 pts |
| Test MAE | ~1.3 pts |
| Test R² | ~0.70 |

## Author

Mohammad Abdullah Ashiq · Rhodes College · [linkedin.com/in/abdullahashiq](https://linkedin.com/in/abdullahashiq)
