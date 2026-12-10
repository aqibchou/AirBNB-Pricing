# Airbnb Dynamic Pricing RL Agent

**COMP 3106 A — Fall 2026 Project**

An RL pricing agent created to maximize revenue for Airbnb listings in Toronto, extended to evaluate short-term vs. long-term **rental arbitrage** profitability, risk-adjusted returns, and **area-level STR/LTR rate and occupancy dynamics**.

## Overview

Airbnb nights are perishable inventory—any unbooked night earns `$0` once check-in passes. This project frames nightly pricing as a 30-day booking-window Markov Decision Process (`days_to_check_in: 30 -> 1`) over `7` discrete price multipliers (`[0.70x, 0.80x, 0.90x, 1.00x, 1.15x, 1.30x, 1.50x]`), trained exclusively on `7,526` active Toronto listings in the Base Market regime and evaluated **zero-shot** on `42` unseen held-out listings across `4` market regimes (`base`, `price_sensitive`, `demand_slump`, `volatile_market`).

To evaluate real-world **rental arbitrage**, each listing's short-term Airbnb revenue is paired with a two-stage Toronto long-term lease estimator (`HistGradientBoostingRegressor` hedonic model, `5-fold CV R² = 0.683`, calibrated to `10` Toronto district asking rents), platform fees (`15%`), cleaning/turnover fees (`$85 / 2.5 = $34`/night), and seasonal utilities/operations.

## Policies Compared

- **Static Baseline (`1.00x`):** Charges a fixed nightly base price.
- **Seasonal + Weekend Heuristic:** Rule-based adjustments for season (`Winter 0.80x`, `Spring/Fall 0.95x`, `Summer 1.20x`), Fri/Sat weekends (`×1.10`), and last-minute (`d <= 5`, `×0.85`).
- **Crisp Tabular Q-Learning:** Discretized `1,920 × 7` Q-table with adaptive Robbins-Monro step sizes (`160k` episodes).
- **Fuzzy Q-Learning (FQL):** Replaces hard lead-time bucket boundaries with a 5-set Ruspini fuzzy membership partition (`Last-Minute` through `Early-Bird`) and normalized LMS TD updates (`200k` episodes).
- **Double DQN (Revenue-Max, $\lambda = 0$):** Dueling Double DQN over `14` continuous state features maximizing expected revenue.
- **Double DQN (Mean-Variance Risk-Averse, $\lambda^* = 0.25$):** Dual-head moment network tracking both first and second revenue moments ($Q_1 = \mathbb{E}[G]$, $Q_2 = \mathbb{E}[G^2]$) to optimize $U_\lambda = Q_1 - \lambda \cdot \mathrm{Var}(G)$.
- **Clairvoyant DP Oracle:** Exact backward-induction dynamic programming upper bound via `3×3` Gauss-Hermite quadrature.

## Key Verified Results (42 Unseen Held-Out Toronto Listings)

| Policy | Base Rev (% Oracle) | Base Profit / Sharpe | 1.4x Price-Sens. (% Oracle) | Demand Slump Profit / Sharpe | Volatile Market (% Oracle) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Baseline (`1.00x`)** | `$58,661` (`79.5%`) | `$9,289` / `+1.31` | `72.2%` | `-$3,469` / `-0.84` | `78.9%` |
| **Seasonal + Weekend Heuristic** | `$66,289` (`89.6%`) | `$14,767` / `+2.32` | `83.3%` | `+$112` / `-0.24` | `88.8%` |
| **Crisp Tabular Q-Learning** | `$64,394` (`87.6%`) | `$12,648` / `+1.94` | `85.6%` | `+$536` / `-0.07` | `86.2%` |
| **Fuzzy Q-Learning (FQL)** | `$63,374` (`86.0%`) | `$11,936` / `+1.79` | `83.6%` | `-$251` / `-0.22` | `84.9%` |
| **Double DQN (Revenue-Max)** | **`$70,034` (`95.3%`)** | **`$16,838`** / `+2.69` | **`94.4%`** | `+$5,217` / `+0.81` | **`94.8%`** |
| **Double DQN (Risk-Averse `λ*=0.25`)** | **`$70,123`** (`95.1%`) | `$16,718` / **`+2.72`** | `93.9%` | **`+$5,327` / `+0.87`** | `94.6%` |
| **Clairvoyant DP Oracle** | `$73,720` (`100.0%`) | `$19,634` / `+3.06` | `100.0%` | `+$7,428` / `+1.26` | `100.0%` |

- **Rental Arbitrage Flips:** Double DQN flips `5` of `6` unprofitable Static leases into profitable arbitrage (`36/42 → 41/42` in Base; `11/42 → 33/42` in Demand Slump).
- **Area-Level STR & LTR Rate and Occupancy Velocity (`src/evaluation/area_dynamics.py`):** Tracks district- and neighbourhood-level same-store YoY STR occupancy velocity (`-7.7%/yr` in East End & `-7.1%/yr` in Church-Yonge/Moss Park vs. `+4.0%/yr` in East York/Dovercourt and `+2.5%/yr` in North York), near-term `30d` vs. `90d` booking fill acceleration (`+15.8 pp` to `+23.4 pp`), and post-2023 Toronto LTR rent cooling vs. suburban resilience.

## Data Sources

- **Inside Airbnb — Toronto (`2026-09-16` snapshot):** `https://data.insideairbnb.com/canada/on/toronto/2026-09-16`
  - `data/listings.csv.gz` — Listing attributes, nightly base prices, minimum-night rules, amenities, and review metrics (`22,050` listings → `7,768` active short-term + `8,487` long-term comps).
  - `data/calendar.csv.gz` — Forward daily listing availability calendar.
  - `visualisations/reviews.csv` — Historical guest review timestamps (`729,202` reviews) for seasonal demand and same-store occupancy velocity estimation.
- **Toronto Long-Term Rental Benchmarks (`data/reference/toronto_district_rents_2026.json`):**
  - TRREB MLS Condo Rental Market Reports (2025–2026, districts `C01`, `C02`, `C08`, `W01`, `E01`).
  - Rentals.ca / Urbanation, liv.rent, and Zumper Toronto neighbourhood rent reports (including 2021–2026 Toronto rent cycle).
  - CMHC Rental Market Survey Toronto CMA zones (Central, North York, Scarborough, Etobicoke, East York).

## Quick Start

```bash
# 1. Preprocess Toronto Inside Airbnb data & two-stage long-term rent estimates
python scripts/prepare_data.py

# 2. Train Tabular Q, Fuzzy Q, Revenue-Max Double DQN, and Risk-Averse Double DQN
python scripts/train_agents.py

# 3. Run multi-regime benchmark, arbitrage screener, and area-level dynamics
python scripts/run_evaluation.py

# 4. Export report figures (fig1–fig7)
python scripts/generate_report_figures.py

# 5. Launch the 7-tab interactive Streamlit dashboard
streamlit run app/dashboard.py
```
