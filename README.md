# Airbnb Dynamic Pricing RL Agent

**COMP 3106 A — Fall 2026 Project**

An RL pricing agent being created to maximize revenue for Airbnb listings.

## Overview

Airbnb nights are perishable inventory—any unbooked night earns `$0` once check-in passes. This project builds a reinforcement learning (RL) dynamic pricing agent to adjust nightly prices across the booking window and maximize expected revenue.

## Initial Scope

At this stage, the project focuses on comparing:
- **Static Baseline:** Charging a fixed nightly base price.
- **Seasonal Baseline:** Rule-based adjustments for seasonality and weekends.
- **Trained RL Agent:** A learned dynamic pricing policy aimed at maximizing revenue.

## Data Sources

- **Inside Airbnb — Toronto (`2026-09-16` snapshot):** `https://data.insideairbnb.com/canada/on/toronto/2026-09-16`
  - `data/listings.csv.gz` — Listing details, nightly base prices, minimum-night rules, and review metrics.
  - `data/calendar.csv.gz` — Forward daily listing availability calendar.
  - `visualisations/reviews.csv` — Historical guest review timestamps for empirical seasonality estimation.
