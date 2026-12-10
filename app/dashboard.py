"""Streamlit dashboard skeleton for comparing Static, Seasonal, and RL pricing agents."""

from __future__ import annotations

import streamlit as st


def main() -> None:
    st.set_page_config(
        page_title="Airbnb Dynamic Pricing RL",
        page_icon="🏠",
        layout="wide",
    )
    st.title("Airbnb Dynamic Pricing RL Agent")
    st.info(
        "Implementation skeleton initialized. Data pipeline, demand simulator, "
        "RL agents, and interactive charts will be connected in upcoming steps."
    )


if __name__ == "__main__":
    main()
