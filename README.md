# Airbnb Dynamic Pricing RL Agent

**COMP 3106 A — Fall 2026 Project**

An RL pricing agent being created to maximize revenue for Airbnb listings in Toronto, extended to evaluate short-term vs. long-term **rental arbitrage** profitability.

## Overview

Airbnb nights are perishable inventory—any unbooked night earns `$0` once check-in passes. This project frames nightly pricing as a 30-day booking-window Markov Decision Process (`days_to_check_in: 30 -> 1`) over `7` discrete price multipliers (`[0.70x, 0.80x, 0.90x, 1.00x, 1.15x, 1.30x, 1.50x]`), so an RL agent can adjust rates dynamically in response to seasonality, weekends, local occupancy tightness, and competitor prices.

To evaluate real-world **rental arbitrage**, each listing's short-term Airbnb revenue is paired with an individualized estimate of long-term residential lease cost, platform fees (`15%`), cleaning/turnover fees, and seasonal utilities/operations.

## Scope & Comparison Plan

The project evaluates dynamic RL pricing policies against rule-based baselines:
- **Static Baseline (`1.00x`):** Charging a fixed nightly base price.
- **Seasonal Baseline:** Rule-based adjustments for seasonality, weekends, and last-minute windows.
- **RL Pricing Agents:** Learned policies trained on the booking-window MDP to maximize revenue and arbitrage profitability.

## Data Sources

- **Inside Airbnb — Toronto (`2026-09-16` snapshot):** `https://data.insideairbnb.com/canada/on/toronto/2026-09-16`
  - `data/listings.csv.gz` — Listing attributes, nightly base prices, minimum-night rules, amenities, and review metrics.
  - `data/calendar.csv.gz` — Forward daily listing availability calendar.
  - `visualisations/reviews.csv` — Historical guest review timestamps for empirical seasonality estimation.
- **Toronto Long-Term Rental Benchmarks (`data/reference/toronto_district_rents_2026.json`):**
  - TRREB MLS Condo Rental Market Reports (2025–2026, districts `C01`, `C02`, `C08`, `W01`, `E01`).
  - Rentals.ca / Urbanation, liv.rent, and Zumper Toronto neighbourhood rent reports.
  - CMHC Rental Market Survey Toronto CMA zones (Central, North York, Scarborough, Etobicoke, East York).
