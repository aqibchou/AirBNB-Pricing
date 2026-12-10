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
