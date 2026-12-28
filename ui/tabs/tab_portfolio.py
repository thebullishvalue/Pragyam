"""
PRAGYAM — The curated book, read through its risk structure.

Holdings first, then the structure that produced them: what each name is,
what share of capital and of variance it carries, and where the two disagree.

Author: @thebullishvalue
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import (
    panel,
    render_chart_panel,
    render_data_table,
    render_empty_state,
    render_section_header,
)
import say
from export import file_name
from ui.shared import counted, money, num, style_spec

# Charts are optional: a missing plotly must degrade this tab to its tables
# and readouts rather than take the whole app down on import.
try:
    from charts import (
        CHART_ROWS,
        create_cluster_correlation_heatmap,
        create_risk_allocation_heatmap,
        create_risk_contribution_chart,
    )
    CHARTS_AVAILABLE = True
except ImportError:                                     # pragma: no cover
    CHARTS_AVAILABLE = False


def _render_portfolio_tab(portfolio: pd.DataFrame, build_file: Callable[[str], bytes]):
    """Tab 1 — the curated book, read through its risk structure.

    This replaces the old conviction-signal overlay. That overlay described a
    score which no longer exists, and which — while it did — had no measurable
    cross-sectional predictive power on this universe (IC ~0.00-0.04, sign
    unstable across horizons). What drives the book now is the covariance
    structure, so that is what the table and heatmaps show.
    """
    _rc = st.session_state.get("run_context") or {}
    _label = style_spec(_rc)["label"]
    if portfolio is None or portfolio.empty:
        render_empty_state("No book yet", "Run an analysis to build one.", action_label="Run Analysis in the rail")
        return
    _at = portfolio.attrs if hasattr(portfolio, "attrs") else {}
    _target = _at.get("nco_rc_target", "none")
    render_section_header("Positions", f"{counted(len(portfolio), 'holding')} · {_label}", icon="briefcase", accent="accent")

    df = portfolio.copy()
    for c in ("cluster", "risk_contribution", "volatility", "corr_to_book"):
        if c not in df.columns:
            df[c] = np.nan
    # Sorted by weight, largest first — the order a holder reads a book in.
    # (The risk heatmap below still groups by cluster, where the block structure
    # is the point.)
    df = df.sort_values("weightage_pct", ascending=False)

    n = len(df)
    eq_share = 100.0 / n if n else 0.0

    # One table primitive for the whole app. This block used to hand-build a
    # <table> with its own <style> inside a components.html iframe — 110 lines
    # of markup that could not inherit a single token from the stylesheet,
    # which is exactly why the theme switch could never reach it.
    view = pd.DataFrame({
        "Symbol": df["symbol"].astype(str),
        "Units": pd.to_numeric(df["units"], errors="coerce"),
        "Price": pd.to_numeric(df["price"], errors="coerce"),
        "Weight %": pd.to_numeric(df["weightage_pct"], errors="coerce"),
        "Value": [money(v, _rc) for v in df["value"]],
        # Cluster is a LABEL, not a quantity: "C3" is not three of anything, and
        # right-aligning it as a number would invite exactly that reading. An
        # unestimated holding has no cluster at all.
        "Group": ["—" if pd.isna(c) else f"{int(c)}" for c in df["cluster"]],
        "Risk Share %": pd.to_numeric(df["risk_contribution"], errors="coerce") * 100,
        "Risk − Weight": (pd.to_numeric(df["risk_contribution"], errors="coerce") * 100
                      - pd.to_numeric(df["weightage_pct"], errors="coerce")),
        "Volatility %": pd.to_numeric(df["volatility"], errors="coerce") * 100,
        "Independence": 1.0 - pd.to_numeric(df["corr_to_book"], errors="coerce").abs(),
    })
    def _downloads() -> None:
        st.download_button("Download Excel", data=lambda: build_file("xlsx"),
                           file_name=file_name(_rc, "xlsx"), key="export-xlsx", on_click="ignore",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("Download CSV", data=lambda: build_file("csv"),
                           file_name=file_name(_rc, "csv"), key="export-csv", on_click="ignore", mime="text/csv")

    _defs = {
        "Weight": "The holding's share of the capital put to work.",
        "Risk Share": f"Its share of the book's risk, measured as variance. An equal share is {eq_share:.2f}%.",
        "Risk − Weight": "Risk share less weight. Green carries less risk than its share of the money, red more."
                         + (" This style aims for equal risk shares, not for a gap of zero." if _target == "equal" else ""),
        "Volatility": f"How much its price moves in a year, estimated from the last {_at.get('nco_obs', 0)} sessions.",
        "Independence": "1 less the size of its correlation with the book. Near 1 it moves on its own; near 0 it moves with "
                        "the book.",
        "Group": "Names whose prices move together share a number. No style weights by it.",
    }
    if view["Risk Share %"].isna().any():
        _defs["—"] = "Too little history, or a price that hardly moves, so no risk estimate."
    with panel("holdings", context=f"{counted(n, 'holding')} · sorted by weight", actions=_downloads,
               footer="The workbook also holds the settings, the notes, the regime and the other styles' books."):
        render_data_table(
            view, show_index=False, label_col="Symbol", max_height=520,
            col_precision={"Units": 0, "Price": 2, "Weight %": 2, "Risk Share %": 2, "Risk − Weight": 2, "Volatility %": 1,
                           "Independence": 2},
            lower_is_better_cols={"Risk − Weight"})
        st.markdown(say.glossary(_defs), unsafe_allow_html=True)

    if not CHARTS_AVAILABLE:
        return

    _drawn = counted(n, "holding") if n <= CHART_ROWS else f"the {CHART_ROWS} largest of {n} holdings"
    render_section_header("Risk Profile", "Where each holding stands among the others, column by column",
                          icon="activity", accent="emerald")
    render_chart_panel(
        create_risk_allocation_heatmap(df), "risk-alloc", context=f"{_drawn} · ranked within each column",
        footer=say.glossary({
            "Colour": "A rank within the column, from green to red. Some cells are red in any book, however well it is spread.",
            "Weight": f"Greenest is closest to an equal share, {eq_share:.2f}%.",
            "Risk share": (f"Greenest is closest to an equal share, {eq_share:.2f}%, which is what this style aims for."
                           if _target == "equal" else
                           "Greenest carries the least of the book's risk. This style does not aim for equal shares."),
            "Volatility": "Greenest is the calmest.",
            "Independence": "Greenest moves most on its own.",
        }))
    render_section_header("Risk Contribution", "Each holding's share of the money beside its share of the risk",
                          icon="bar-chart-2", accent="accent")
    _expect = {
        "equal": "Level bars: this style solves for equal risk shares. The number of positions and the cap then move the "
                 "book a little away from that.",
        "cluster": "Uneven bars. This style splits the money between the two halves of a list ordered by correlation, then "
                   "between their halves, so a small share inside a large group is as intended.",
    }.get(_target, "Uneven bars. This style does not manage risk: they show where it falls.")
    _bars = {
        "Grey": "Share of the money.",
        "Coloured": "Share of the risk: red where it is more than 15% above an equal share, green where it is not.",
        "Dashed line": f"An equal share, {eq_share:.2f}%.",
        "Expect": _expect,
    }
    if _target == "equal":
        _bars["Spread"] = ("How far the risk shares differ; 0.000 is no difference. Solved is the method's own answer, held is "
                           "the book after the number of positions and the cap.")
    render_chart_panel(create_risk_contribution_chart(df), "risk-contrib", context=_drawn, footer=say.glossary(_bars))

    corr = portfolio.attrs.get("corr_matrix")
    labels = portfolio.attrs.get("cluster_labels")
    if corr is not None and not getattr(corr, "empty", True):
        k = portfolio.attrs.get("nco_clusters", 0)
        sil = portfolio.attrs.get("nco_silhouette", 0.0)
        _parts = "" if num(sil) is None else f" · separation {sil:.2f}"
        render_section_header("Groups", "Which of the universe's names move together", icon="layers", accent="violet")
        render_chart_panel(
            create_cluster_correlation_heatmap(corr, labels), "cluster-corr", context=f"{counted(k, 'group')}{_parts}",
            footer=say.glossary({
                "Colour": "Red pairs move together, green pairs move opposite ways, pale pairs have little to do with each other.",
                "White lines": "Where one group ends. A red block between them is one bet under several names.",
                "Separation": "How cleanly the groups part, from −1 to 1 (a silhouette score). Near 0 the names are close to "
                              "a single group, which no weighting can spread.",
                "Use": "For reading only: no style weights by these groups.",
            }))

