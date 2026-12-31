"""
PRAGYAM — The run's settings, and the method that produced the book.

Everything here comes from the FROZEN run context - the settings this book
was actually built under, never the live sidebar.

Author: @thebullishvalue
"""

from __future__ import annotations

import html as html_module
from typing import Any, Dict, List

import streamlit as st

from ui.components import (
    render_kv_table,
    render_section_header,
)
from ui.shared import num, style_spec, unfunded_symbols
from nco import MIN_COVERAGE, TREND_WARM
from ui.theme import VERSION


def _render_system_tab(training_window: List):
    """Tab — System configuration + methodology reference (Obsidian Quant)."""
    # ── Configuration — the run's settings as a clean KV readout ───────────────
    render_section_header("Run Settings", "What this book was built with",
                          icon="settings", accent="cyan")
    # Everything here comes from the FROZEN run_context — the settings this book
    # was actually built under, never the live sidebar. Browsing after a run
    # must not relabel a curated portfolio.
    _ctx = st.session_state.get("run_context") or {}
    _pf = st.session_state.get("portfolio")
    _at: Dict[Any, Any] = _pf.attrs if _pf is not None and hasattr(_pf, "attrs") else {}
    _style = _ctx.get("investment_style", "—")
    _spec = style_spec(_ctx)
    _max_eff_at = _at.get("max_pos_pct_eff")
    _max_eff = float(_max_eff_at if _max_eff_at is not None
                     else st.session_state.max_pos_pct)
    _max_relaxed = abs(_max_eff - st.session_state.max_pos_pct) > 1e-9
    _disp = num(_at.get("nco_rc_dispersion"))
    _solved = num(_at.get("nco_rc_dispersion_solved"))
    _conc = num(_at.get("nco_rc_concentration"))
    _vol = num(_at.get("nco_port_vol_ann"))
    # Two universes now, and the readout has to keep them apart: what the
    # allocator SPREAD CAPITAL over, and what the risk numbers were ESTIMATED
    # on. They diverge only for a style that needs no covariance (Equal Weight),
    # which is precisely the case where reporting one as the other would be a
    # lie about which names were considered. See nco.compute_nco_portfolio.
    _needs_cov = bool(_at.get("nco_needs_covariance", True))
    _cov_ok = bool(_at.get("nco_cov_estimable", True))
    _n_alloc = int(_at.get("nco_universe", 0) or 0)
    _n_est = int(_at.get("nco_estimation_universe", _n_alloc) or 0)
    _diag_excl = _at.get("nco_diagnostic_excluded") or {}
    _rc_cov = num(_at.get("nco_rc_coverage"))
    _uncovered = int(_at.get("nco_positions_uncovered", 0) or 0)
    details = {
        "Version": VERSION,
        "Style": _style,
        "How It Weighs": _spec["formula"],
        "Groups": ("—" if not _cov_ok else
                          f"{_at.get('nco_clusters', '—')} "
                          f"· separation {num(_at.get('nco_silhouette')) or 0:.2f}"
                          + ("" if _spec["uses_clusters"] else " · for reading only")),
        "Spread of Risk Shares": (
            f"{_disp:.3f}"
            + (f" held, {_solved:.3f} solved" if _solved is not None
               and _spec["rc_target"] == "equal" else "")
            + (" · aims for 0.000" if _spec["rc_target"] == "equal" else " · not aimed for")
            if _disp is not None else "—"),
        "Largest Risk Share": (f"{_conc:.2f}× an equal share" if _conc is not None else "—"),
        "Positions": (
            f"{_at.get('nco_positions_delivered', 0)} of "
            f"{_at.get('nco_positions_requested', '—')} asked for"
            + ("" if not _at.get("nco_positions_short")
               else f" · {_at['nco_positions_short']} short ("
                    + ("no more names it could hold"
                       if _at.get("nco_short_cause") == "universe"
                       else "no more names trend below the average"
                       if _at.get("nco_short_cause") == "trend_side"
                       else "its two halves hold no more"
                       if _at.get("nco_short_cause") == "twin_mix"
                       else "the style gave some no weight") + ")")
            + (f" · {len(unfunded_symbols(_at))} below one share (0 units)"
               if unfunded_symbols(_at) else "")),
        "Universe": (
            f"{_n_alloc} could be held"
            + (f" of {_at['nco_universe_requested']} with a price"
               if _at.get("nco_universe_requested") else "")
            + (f" · {len(_at.get('nco_universe_excluded') or {})} left out"
               f" (under {num(_at.get('nco_coverage_required')) or MIN_COVERAGE:.0%} history)"
               if _at.get("nco_universe_excluded") else
               f" · {len(_at['nco_trend_excluded'])} without a trend reading"
               if _at.get("nco_trend_excluded") else
               " · none left out" if _at.get("nco_trend_names") is not None else
               " · none left out" if not _needs_cov else "")
            + (f" · {len(_at.get('nco_degenerate') or {})} with a frozen or barely moving price"
               if _needs_cov and _at.get("nco_degenerate") else "")),
        "Names in the Risk Estimate": (
            f"{_n_est} of {_n_alloc}"
            + (f" · {len(_diag_excl)} with under "
               f"{num(_at.get('nco_coverage_required')) or MIN_COVERAGE:.0%} history"
               if _diag_excl and not _needs_cov else "")
            + (f" · {_rc_cov:.0%} of the book by weight"
               if _rc_cov is not None and _rc_cov < 0.999 else "")),
        "Days in the Risk Estimate": f"{_at.get('nco_obs', 0)} sessions",
        "Expected Volatility": (f"{_vol:.2%} a year" if _vol is not None else "—")
                              + (f" · from {_rc_cov:.0%} of the book by weight"
                                 if _vol is not None and _rc_cov is not None
                                 and _rc_cov < 0.999 else ""),
        "Most in One Holding": f"{_max_eff*100:.1f}%" + (f" · raised from {st.session_state.max_pos_pct*100:.0f}%, too low for this many positions" if _max_relaxed else ""),
        "Prices": "Yahoo Finance · daily closes",
        "Regime History": f"{len(training_window)} sessions",
    }
    render_kv_table(details)
    # What limited the book is in the notes above, on every page: a second copy here could word it differently.
    render_section_header("Curation Method", "How this style builds a book, and what it has done",
                          icon="target", accent="emerald")
    _m_spec = style_spec(st.session_state.get("run_context") or {})
    _lede = (
        'Every name gets the same amount of money, and nothing is estimated to decide it. The risk figures are worked '
        'out afterwards, so the risk an equal split leaves uneven can be seen.'
        if _m_spec["short"] == "EQUAL" else
        'The money goes to the names whose trend is furthest below the universe&rsquo;s average. The risk figures are '
        'worked out afterwards.'
        if not _m_spec.get("needs_covariance", True) else
        'Half the money goes to strong names that move apart, half to the mix that spreads risk the widest. The first '
        'half expects trends to carry on; the second forecasts nothing.'
        if _m_spec["short"] == "TWIN" else
        'The money is divided by how much the names move and how far they move together. Nothing here forecasts '
        'returns: the aim is to spread risk, not to pick winners.'
    )
    _ranks = _m_spec["short"] in ("REVERSAL", "TWIN")
    _bound_label = "The limit on ranking" if _ranks else "Why not forecast"
    _bound_body = (
        'Few names move on their own: the 30 ETFs behave like about two separate bets, so ranking them can add only '
        'about 1% a year. Trends also turn: after a sharp fall this style is slow to join the rebound. It is meant for '
        'the ETF list, rebuilt every month.'
        if _m_spec["short"] == "TWIN" else
        'Few names move on their own: the 30 ETFs behave like about two separate bets, so ranking them can add only '
        'about 1% a year. This style belongs on a wide list of stocks, bought after market-wide falls and held for years.'
        if _ranks else
        'Few names move on their own: the 30 ETFs behave like about two separate bets, so even a good forecast could add '
        'only about 1% a year. How names move together can be estimated far better than what they will return.'
    )
    method_html = (
        '<div class="intel-method-card">'
            '<div class="intel-method-header">'
                '<div class="intel-method-title">From Prices to Holdings</div>'
                '<div class="intel-method-pill">'
                    'estimate &rarr; weigh &rarr; size'
                '</div>'
            '</div>'
            '<div class="intel-method-lede">'
                + _lede
            + '</div>'
            '<div class="intel-method-grid">'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">What it estimates</div>'
                    '<div class="tile-body">'
                        f'Risk, from the last {_at.get("nco_obs", 0)} sessions of daily returns. A name with under '
                        f'{MIN_COVERAGE:.0%} of them '
                        + ('cannot be held by this style.' if _m_spec.get("needs_covariance", True) else
                           'is still held, without risk figures.')
                        + ' Names whose prices move together are also put in groups, which are for reading only.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">How it weighs</div>'
                    '<div class="tile-body">'
                        + {
                            "EQUAL": ('The same share for every name, <code>1/N</code>. It estimates nothing, so any name '
                                      'with a price can be held, even one listed last month.'),
                            "ERC": ('Weights are solved until every holding adds the same share of the book&rsquo;s '
                                    'risk. The Risk Contribution chart on Holdings shows whether they do.'),
                            "HRP": ('Names are put in a list, the ones that move together side by side. The list is split '
                                    'in halves again and again, and each time the calmer half gets more money. The answer '
                                    'is the average of three estimates, each a month apart.'),
                            "REVERSAL": (f'It needs {TREND_WARM + 1} closes. A name&rsquo;s trend is the average of its 63-, '
                                         '126- and 252-session moves, each measured against the name&rsquo;s own usual '
                                         'swings, as in Anumaan. The further a trend is below the universe&rsquo;s '
                                         'average, the more it gets; names above the average are not held, so there can '
                                         'be fewer than you ask for.'),
                            "TWIN": ('Half: names are ranked on ten readings of trend. The strongest is taken, then '
                                     'one at a time the strong names least like those already taken, up to twelve, with '
                                     'the same share of the risk each. Other half: the mix whose own swings are smallest '
                                     'beside those of its parts. A name can be in both.'),
                          }.get(_m_spec["short"], html_module.escape(str(_m_spec["formula"])))
                    + '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">What it has done</div>'
                    '<div class="tile-body">'
                        # Escaped: the registry's evidence is prose, and a "<"
                        # in a quoted t-statistic must not open a tag.
                        + html_module.escape(str(_m_spec["evidence"]), quote=False)
                              .replace("--", "&mdash;")
                    + '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    f'<div class="tile-label">{_bound_label}</div>'
                    '<div class="tile-body">'
                        + _bound_body
                    + '</div>'
                '</div>'

            '</div>'
        '</div>'
    )
    st.markdown(method_html, unsafe_allow_html=True)
