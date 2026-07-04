# ⚽ Football Legend Prediction with Graph Neural Networks

> **Can a graph neural network identify Ballon d'Or-level players by looking at who they play alongside?**

This project predicts whether a professional footballer will ever be nominated for the **Ballon d'Or** by combining individual career statistics with a **weighted teammate network** built from 16 seasons of Premier League and La Liga data (2008–2024).

Built for *Data Science Methods for Large Scale Graphs* — a course in the Master's in Data Science program at Johns Hopkins University.

---

## Results at a Glance

| Metric | GAT (Ours) | LR Baseline | Improvement |
|--------|-----------|-------------|-------------|
| F1-Score | **0.2133** | 0.1458 | **+46.3%** |
| ROC-AUC | **0.9673** | 0.9143 | **+5.8%** |
| Accuracy | **91.0%** | 87.5% | +4.0% |
| Legend Recall | **89%** | 78% | +14% |

> **ROC-AUC of 0.97:** Pick a random legend and a random non-legend — there is a 97% chance the model ranks the legend higher.

**The α discovery:** The model learned on its own (via a learnable skip-connection weight) that individual stats and the teammate graph are almost exactly equally important — α converged to **0.503**.

---

## Dataset

| Property | Value |
|----------|-------|
| Data source | [FBref](https://fbref.com) via `soccerdata` |
| Leagues | Premier League + La Liga |
| Seasons | 2008/09 – 2023/24 (16 seasons) |
| Players (nodes) | 3,277 |
| Teammate edges | 207,676 |
| Legends (label = 1) | 67 Ballon d'Or nominees |
| Non-legends (label = 0) | 3,210 |

**Features per player (9 total):** matches played, minutes, shots, shots on target, tackles won, interceptions, position — plus goals and assists used only to define the label (excluded from the feature matrix to prevent leakage).

**Edge weight** = number of seasons two players shared the same club. Long-term teammates receive stronger edges (max weight = 15).

**Label** = whether a player appears on any official France Football Ballon d'Or nominee list between 2008 and 2024. This is position-neutral: goalkeepers, defenders, and midfielders are included alongside attackers.

---

## Model Architecture

```
Input (9 stats per player)
     │
     ├──── Stats Path: Linear(9 → 2)  ────────────────────┐
     │                                                      │
     └──── Graph Path:                                      ▼
              GAT Layer 1 (4 heads × 16 dim, edge_attr)   α × stats + (1−α) × graph
              GAT Layer 2 (1 head, edge_attr)         →   log_softmax → Legend / Not Legend
```

- **Learnable α:** initialised at 0.5, converges to ~0.503 — the model finds the balance itself
- **Edge-aware attention:** both GAT layers receive edge weights (shared seasons), so long-term teammates have stronger influence
- **Class imbalance:** handled via cross-entropy loss weights computed from training labels only

---

## Key Findings

### 1. The graph genuinely helps
GAT outperforms logistic regression (same features, no graph) by **+46% F1** on full career data and **+33%** on early career data. The teammate network adds real signal beyond individual statistics.

### 2. Early career prediction works
Using only the first 3 seasons of data, the model correctly identifies **15 of 18 legends** in the test set. Iniesta and Xavi were both predicted at **100% confidence** from 0 career shots — their early Barcelona teammates (Messi, Puyol, Valdés) told the entire story.

### 3. Missed legends are explainable
The 3 missed legends all have clear reasons:
- **Gerard Moreno** — spent early career at smaller La Liga clubs
- **Luka Modrić** — early career at Tottenham, fewer legend neighbours
- **Marc-André ter Stegen** — goalkeepers have 0 shots, a weaker individual signal

---

## Repo Structure

```
football_gnn.ipynb        ← Main notebook (runs end-to-end)
README.md
requirements.txt
docs/
└── football_gnn_presentation.pptx
```

---

## Installation & Usage

**1. Clone the repo**
```bash
git clone https://github.com/arulpanditaa/football-legend-gnn.git
cd football-legend-gnn
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the notebook**
```bash
jupyter notebook football_gnn.ipynb
```

> **Note:** The first run fetches data live from FBref via `soccerdata`. This takes several minutes and requires an internet connection. Subsequent runs use `soccerdata`'s local cache automatically.

---

## Requirements

See `requirements.txt`. Core dependencies:

| Package | Purpose |
|---------|---------|
| `soccerdata` | FBref data scraping |
| `torch` + `torch-geometric` | GAT model |
| `scikit-learn` | Logistic regression baseline, metrics |
| `pandas` / `numpy` | Data processing |
| `matplotlib` / `seaborn` | Visualisations |
| `networkx` | Ego-network plots |

---

## Methodology Notes

- **No data leakage:** min-max normalisation is fitted on the training set only and applied to test
- **Class imbalance:** loss weights computed from training labels only (`n_neg / n_pos ≈ 48×`)
- **Ablation study:** 4 configurations of hidden dimension × learning rate tested; `hidden=16, lr=0.005` outperforms the default
- **Ballon d'Or labels:** sourced from official France Football nominee lists 2008–2024. Position-neutral by design

---

## Limitations

- **Name matching:** player identity relies on FBref name strings. Accents and name changes can cause mismatches with the Ballon d'Or nominee set.
- **Two leagues only:** players who spent their careers elsewhere (e.g. Bundesliga) are absent entirely.
- **No transfer timing:** the model sees career totals, not the order of club moves, which may affect edge interpretation.

---

## Presentation

See [`docs/football_gnn_presentation.pptx`](docs/football_gnn_presentation.pptx) for the full project slides.

---

## Citation / Data Sources

- Player statistics: [FBref.com](https://fbref.com) via the [`soccerdata`](https://github.com/probberechts/soccerdata) library
- Ballon d'Or nominee lists: [France Football](https://www.francefootball.fr/) (official annual announcements 2008–2024)

---

*Data Science Methods for Large Scale Graphs · Johns Hopkins University · Master's in Data Science*
