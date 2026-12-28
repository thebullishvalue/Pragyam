"""
PRAGYAM — Curated units, written into broker order templates.

The natural final step of the flow: curate -> sync -> execute. Reads the LIVE
portfolio, so what is written is what is held.

Author: @thebullishvalue
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import (
    panel,
    panel_foot,
    render_empty_state,
    render_note,
    render_section_header,
    render_table_panel,
)

from ui.shared import counted
from ui import usage
from logger_config import get_console

log = get_console()


def _order(item) -> Tuple[Optional[str], dict]:
    """An entry's (symbol, params), or (None, {}) for one that is not an order. The files are the reader's
    own: one odd entry must not cost them the rest."""
    instrument, params = (item.get(k) for k in ("instrument", "params")) if isinstance(item, dict) else (None, None)
    symbol = instrument.get("tradingsymbol") if isinstance(instrument, dict) else None
    if not isinstance(symbol, str) or not symbol or not isinstance(params, dict):
        return None, {}
    return symbol, params


def _is_sell(params: dict) -> bool:
    """A sell order. The book says what to hold, so its units belong in buy orders only."""
    side = params.get("transactionType") or params.get("transaction_type") or ""
    return str(side).strip().upper() in ("SELL", "S")


def _sync_broker_json(json_data, quantity_map: Dict[str, int]) -> Tuple[list, int, int]:
    """Map curated per-symbol units into a broker order-template JSON.

    Walks each instrument in the template, and where its
    ``instrument.tradingsymbol`` matches a curated holding WITH units > 0,
    writes the holding's unit count into ``params.quantity``. A match with
    units == 0 is left untouched rather than zeroing out the template's
    existing quantity — the method card promises non-matching instruments
    are "untouched", and a matched-but-zero-unit holding silently
    zeroing a possibly-intentional manual quantity was a third, undocumented
    case (see AUDIT_DIRECTIVES.md B8). A SELL order is left as it was. Returns (mutated JSON, instruments
    updated, instruments matched-but-skipped-for-zero-units).
    """
    if not isinstance(json_data, list):
        # Said, not skipped: a file of another shape used to sync nothing and read NO MATCH.
        raise ValueError("not a broker basket: expected a JSON list of orders")
    updated = 0
    skipped_zero = 0
    for item in json_data:
        symbol, params = _order(item)
        if symbol is None or symbol not in quantity_map or _is_sell(params):
            continue
        if quantity_map[symbol] > 0:
            params["quantity"] = quantity_map[symbol]
            updated += 1
        else:
            skipped_zero += 1
    return json_data, updated, skipped_zero


def _sync_gaps(templates: List[list], quantity_map: Dict[str, int]) -> Tuple[List[str], List[str]]:
    """(template instruments the book does not fund, funded holdings in no template).

    The first keep the quantity already in the file, so importing it still orders them;
    the second are bought by no file. Neither shows in the count of instruments updated.
    """
    seen, kept = set(), set()
    for symbol, params in (_order(i) for t in templates for i in t):
        if symbol is None:
            continue
        if not _is_sell(params):
            seen.add(symbol)
        try:
            quantity = float(params.get("quantity") or 0)
        except (TypeError, ValueError):
            quantity = 0.0
        if quantity > 0 and (quantity_map.get(symbol, 0) <= 0 or _is_sell(params)):
            kept.add(symbol)
    funded = {s for s, u in quantity_map.items() if u > 0}
    return sorted(kept), sorted(funded - seen)


def _sync_repeats(templates: List[list], quantity_map: Dict[str, int]) -> Dict[str, int]:
    """Funded holdings the templates order more than once: {symbol: orders}. Each order carries the
    holding's full units, so importing them all buys it that many times over."""
    orders = Counter(s for s, params in (_order(i) for t in templates for i in t) if s and not _is_sell(params))
    return {s: k for s, k in sorted(orders.items()) if k > 1 and quantity_map.get(s, 0) > 0}


def _render_broker_sync_tab(portfolio: pd.DataFrame):
    """Tab — Broker JSON Sync: write curated units into broker order templates.

    Reads the LIVE curated portfolio (no CSV re-upload) and maps each holding's
    unit count onto the matching instrument's ``params.quantity`` in every
    uploaded broker template (e.g. Kite ETF.json), producing ready-to-import
    order files. The natural final step of the flow: curate → sync → execute.
    """
    import json as _json

    render_section_header(
        "Order Templates",
        "Curated units written into broker order files · curate → sync → execute",
        icon="download",
        accent="cyan",
    )

    # Guard: nothing to sync until a portfolio has been curated.
    if portfolio is None or portfolio.empty or "symbol" not in portfolio.columns or "units" not in portfolio.columns:
        render_empty_state(
            "No curated portfolio",
            "The sync reads the live curated book directly, so there is nothing to map "
            "onto a broker template until a book exists.",
            action_label="Run Analysis in the rail",
        )
        return

    # Build the symbol → units map from the live portfolio (units ≥ 0, integer).
    qty_map: Dict[str, int] = {
        str(sym): int(u)
        for sym, u in zip(portfolio["symbol"], portfolio["units"].fillna(0))
    }
    tradable = sum(1 for u in qty_map.values() if u > 0)

    # ── ONE COLUMN, BECAUSE THE FLOW IS ONE SEQUENCE ─────────────────────
    # This was a 50/50 split: status card and uploader left, results table and
    # downloads right. Upload → sync → download is linear, so the split made
    # the reader zig-zag — and the status card had to end with "download the
    # import-ready files on the right", which is a component pointing at
    # another column because the layout could not carry the order itself.
    #
    # It also gave one file input the same width as a table plus N actions, and
    # stated its counts as a sentence where every other page in the app states
    # counts as cards.
    # Process uploaded templates once, up front, so both columns read the same
    # deterministic result set (status card, results table, download buttons).
    json_files = st.session_state.get("broker_sync_json_uploader")
    # (fname, payload_or_None, updated_count, skipped_zero_count, error_or_None)
    results: List[Tuple[str, Optional[str], int, int, Optional[str]]] = []
    synced: List[list] = []
    if json_files:
        for j_file in json_files:
            try:
                j_file.seek(0)
                content = _json.load(j_file)
                updated_json, count, skipped_zero = _sync_broker_json(content, qty_map)
                results.append((j_file.name, _json.dumps(updated_json, indent=4), count, skipped_zero, None))
                synced.append(updated_json)
            except Exception as e:
                results.append((j_file.name, None, 0, 0, str(e)))
    n_templates = len(results)
    ok = sum(1 for _, p, _, _, _ in results if p is not None)
    _kept, _absent = _sync_gaps(synced, qty_map)
    total_updated = sum(c for _, p, c, _, _ in results if p is not None)
    total_skipped_zero = sum(s for _, p, _, s, _ in results if p is not None)

    # This tab re-runs on every widget interaction, and re-logging an unchanged
    # result on each one would drown the run trace it sits under. The fingerprint
    # makes the log fire on a CHANGE — a new upload, a different book — which is
    # the only time there is something new to say.
    if results:
        _sync_print = (tuple(sorted((f, c, s, e is not None) for f, _, c, s, e in results)),
                       tradable)
        if st.session_state.get("_broker_sync_logged") != _sync_print:
            st.session_state["_broker_sync_logged"] = _sync_print
            with log.task("Broker sync",
                          f"{counted(n_templates, 'template')} · {counted(tradable, 'tradable holding')}") as _t:
                for _fname, _payload, _count, _skipped, _err in results:
                    if _err is not None:
                        _t.item(_fname, f"FAILED — {_err}")
                    else:
                        _t.item(_fname, f"{counted(_count, 'instrument')} updated"
                                        + (f" · {_skipped} matched at zero units, left untouched"
                                           if _skipped else ""))
                if ok == n_templates:
                    _t.ok(f"{counted(total_updated, 'instrument')} written across {counted(ok, 'template')}"
                          + (f" · {total_skipped_zero} skipped at zero units"
                             if total_skipped_zero else ""))
                else:
                    _t.warn(f"{ok} of {counted(n_templates, 'template')} synced · "
                            f"{n_templates - ok} failed")


    # ── INPUT | OUTPUT, 5/12 and 7/12 ────────────────────────────────────
    # Two columns, but not the two this page had. The old split was status
    # card | results table, which is one reading cut in half — the card even
    # had to end with "download the files on the right". These two are
    # genuinely parallel: what you give the page, and what it gives back. The
    # eye crosses once, left to right, and never comes back.
    #
    # Weighted because they are not peers: a file input is a compact control,
    # a results table wants the measure. See `st-key-split-` in theme.css.
    with st.container(key="split-broker-sync"):
        _in, _out = st.columns(2, gap="medium")

        with _in:
            st.file_uploader(
                "Upload broker JSON templates",
                type=["json"],
                accept_multiple_files=True,
                help="Your original broker order files (e.g. Kite ETF.json). Each "
                     "instrument's quantity is set from the curated units for its "
                     "trading symbol.",
                key="broker_sync_json_uploader",
                label_visibility="collapsed",
            )
            render_note(
                f"The curated book holds **{counted(tradable, 'tradable holding')}**. Every "
                "instrument whose trading symbol matches one of them has its "
                "**params.quantity** rewritten; everything else is left exactly as it "
                "was, and your original files are never modified."
            )

        with _out:
            if n_templates == 0:
                render_empty_state(
                    "Nothing synced yet",
                    "Upload one or more broker order templates and the mapped result "
                    "appears here, ready to download.",
                    action_label="Kite exports one file per basket, e.g. ETF.json",
                )
            else:
                # The same table primitive as the holdings book — a third
                # hand-rolled <table> used to live here, on the one page whose
                # output goes to a broker.
                _rows = []
                for fname, payload, count, skipped_zero, err in results:
                    if err is not None:
                        _rows.append({"Template": fname, "Updated": np.nan,
                                      "Status": "ERROR"})
                        continue
                    # Distinguish "matched nothing at all" from "matched, but
                    # every match was a 0-unit holding left untouched" — the old
                    # NO MATCH label conflated both (AUDIT_DIRECTIVES.md B8).
                    if count > 0:
                        status = "SYNCED"
                    elif skipped_zero > 0:
                        status = f"SKIPPED · {skipped_zero} @ 0 units"
                    else:
                        status = "NO MATCH"
                    _rows.append({"Template": fname, "Updated": float(count),
                                  "Status": status})
                render_table_panel(
                    pd.DataFrame(_rows), "sync-results",
                    context=f"{ok} of {n_templates} synced · "
                            f"{counted(total_updated, 'instrument')} updated"
                            + (f" · {total_skipped_zero} left at 0 units"
                               if total_skipped_zero else ""),
                    show_index=False, label_col="Template",
                    col_precision={"Updated": 0},
                    max_height=320,
                )
                _errors = [f"**{fname}**: {err}" for fname, _p, _c, _s, err in results if err]
                if _errors:
                    render_note("Not synced — " + "; ".join(_errors) + ".")
                _repeats = _sync_repeats(synced, qty_map)
                if _repeats:
                    render_note(
                        f"**{counted(len(_repeats), 'holding')} ordered more than once** in these files: "
                        + ", ".join(f"{s} ({k} orders)" for s, k in _repeats.items())
                        + ". Each order carries the holding's full units, so import only one of them "
                        "into an account.")
                if synced and _absent:
                    render_note(
                        f"**{counted(len(_absent), 'holding')} missing from the uploaded templates**, so no file "
                        f"orders them: {', '.join(_absent)}.")
                if _kept:
                    render_note(
                        f"**{counted(len(_kept), 'instrument')} this book does not buy will keep the "
                        f"quantity in your file** (a sell order, or a name outside the book), so importing "
                        f"it still orders them: "
                        f"{', '.join(_kept)}. Remove them if you want only this book.")
                _ready = [(_i, fname, payload) for _i, (fname, payload, _c, _s, err) in enumerate(results)
                          if payload is not None and err is None]
                if _ready:
                    with panel("broker-files", context=f"Updated templates · {len(_ready)} to import"), \
                            panel_foot("broker-files", "Your files, with this book's quantities."):
                        for _i, fname, payload in _ready:
                            st.download_button(
                                label=f"Download {fname}",
                                data=payload,
                                file_name=f"updated_{fname}",
                                mime="application/json",
                                key=f"broker_sync_dl_{_i}_{fname}",
                                on_click=lambda: usage.event("export", "ok", "broker basket"),
                            )

    # ── Full-width METHOD card (Obsidian Quant fidelity) — mirrors the
    #    Intelligence tab's method card: header + pill + lede + tile grid.
    method_html = (
        '<div class="intel-method-card">'
            '<div class="intel-method-header">'
                '<div class="intel-method-title">How the Sync Works</div>'
                '<div class="intel-method-pill">'
                'symbol → units → params.quantity'
                '</div>'
            '</div>'
            '<div class="intel-method-lede">'
                'The Broker Sync closes the loop from a curated book to broker execution. '
                'It reads the <strong>live curated portfolio</strong> directly — no CSV '
                're-upload — and writes each holding\'s unit count into the matching '
                'instrument of every broker order template you upload.'
            '</div>'
            '<div class="intel-method-grid">'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">Source</div>'
                    '<div class="tile-body">'
                        'The live curated portfolio in memory — its <code>symbol</code> and '
                        '<code>units</code> columns, exactly as shown on the Holdings page. '
                        'Nothing to export or re-import.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">Mapping</div>'
                    '<div class="tile-body">'
                        'For each instrument in a template, if its '
                        '<code>instrument.tradingsymbol</code> matches a curated holding, '
                        'that holding\'s units are written to <code>params.quantity</code>.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">Templates</div>'
                    '<div class="tile-body">'
                        'Standard broker order JSONs (e.g. Kite <code>ETF.json</code>). '
                        'Upload as many as you like; each is synced and offered as a '
                        'separate <code>updated_*</code> download.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">Safety</div>'
                    '<div class="tile-body">'
                        'Non-destructive: instruments with no matching holding, or matching a '
                        'holding curated at <strong>0 units</strong>, are left '
                        '<strong>untouched</strong> rather than zeroed out — and the original '
                        'files are never modified, you download fresh copies.'
                    '</div>'
                '</div>'

            '</div>'
        '</div>'
    )
    st.markdown(method_html, unsafe_allow_html=True)
