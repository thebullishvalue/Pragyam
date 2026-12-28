"""
PRAGYAM — Curated units, written into broker order templates.

The natural final step of the flow: curate -> sync -> execute. Reads the LIVE
portfolio, so what is written is what is held.

Author: @thebullishvalue
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import html
import json

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import (
    panel,
    panel_foot,
    render_empty_state,
    render_notice_rail,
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


def _why_not(e: Exception) -> str:
    """Why a file was not read, in the reader's words; the error itself goes to the log."""
    log.error(f"Broker file not read: {type(e).__name__}: {e}")
    if isinstance(e, (json.JSONDecodeError, UnicodeDecodeError)):
        return "it is not a JSON file"
    if isinstance(e, ValueError):
        return "it is not a list of orders"
    return "it could not be read"


def _sync_notices(results: list, repeats: Dict[str, int], absent: List[str], kept: List[str]) -> List[dict]:
    """What the reader must know before importing the files, worst first."""
    esc = html.escape
    out = []
    failed = [(f, err) for f, _p, _c, _s, err in results if err]
    if failed:
        out.append({"kind": "danger", "title": f"{counted(len(failed), 'file')} not read",
                    "body": "; ".join(f"{esc(f)}: {esc(err)}" for f, err in failed)
                            + ". Export the basket from your broker again."})
    if repeats:
        out.append({"kind": "warning", "title": f"{counted(len(repeats), 'holding')} ordered more than once",
                    "body": ", ".join(f"{esc(s)} ({k} orders)" for s, k in repeats.items())
                            + ". Each order carries the holding's full units, so import only one of them."})
    if absent:
        out.append({"kind": "warning", "title": f"{counted(len(absent), 'holding')} in none of your files",
                    "body": f"No file orders {', '.join(map(esc, absent))}. Add them to a basket, or buy them "
                            "separately."})
    if kept:
        out.append({"kind": "warning", "title": f"{counted(len(kept), 'other name')} still ordered by your files",
                    "body": f"{', '.join(map(esc, kept))}: a sell order, or a name this book does not buy. Importing "
                            "the file still places them, at the quantity already there."})
    return out


def _render_broker_sync_tab(portfolio: pd.DataFrame):
    """Tab — Broker JSON Sync: write curated units into broker order templates.

    Reads the LIVE curated portfolio (no CSV re-upload) and maps each holding's
    unit count onto the matching instrument's ``params.quantity`` in every
    uploaded broker template (e.g. Kite ETF.json), producing ready-to-import
    order files. The natural final step of the flow: curate → sync → execute.
    """
    render_section_header(
        "Order Files",
        "Put this book's units into your broker's order files",
        icon="download",
        accent="cyan",
    )

    # Guard: nothing to sync until a portfolio has been curated.
    if portfolio is None or portfolio.empty or "symbol" not in portfolio.columns or "units" not in portfolio.columns:
        render_empty_state(
            "No book yet",
            "There are no units to put into an order file until a book is built.",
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
                content = json.load(j_file)
                updated_json, count, skipped_zero = _sync_broker_json(content, qty_map)
                results.append((j_file.name, json.dumps(updated_json, indent=4), count, skipped_zero, None))
                synced.append(updated_json)
            except Exception as e:
                results.append((j_file.name, None, 0, 0, _why_not(e)))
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
                "Broker order files",
                type=["json"],
                accept_multiple_files=True,
                help="The JSON files your broker exports, such as a Kite basket. Each buy order's "
                     "quantity is set to the units this book holds of that symbol. Your own "
                     "file is not changed: you download a new copy.",
                key="broker_sync_json_uploader",
                label_visibility="visible",
            )

        with _out:
            if n_templates == 0:
                render_empty_state(
                    "No files yet",
                    f"This book has {counted(tradable, 'holding')} to order. Upload your order files and "
                    "the updated copies appear here to download.",
                    action_label="Kite exports one file per basket, for example ETF.json",
                )
            else:
                # The same table primitive as the holdings book — a third
                # hand-rolled <table> used to live here, on the one page whose
                # output goes to a broker.
                _rows = []
                for fname, payload, count, skipped_zero, err in results:
                    if err is not None:
                        _rows.append({"File": fname, "Updated": np.nan,
                                      "Status": "Not read"})
                        continue
                    # Distinguish "matched nothing at all" from "matched, but
                    # every match was a 0-unit holding left untouched" — the old
                    # NO MATCH label conflated both (AUDIT_DIRECTIVES.md B8).
                    if count > 0:
                        status = "Updated"
                    elif skipped_zero > 0:
                        status = f"Unchanged · {counted(skipped_zero, 'holding')} below one share"
                    else:
                        status = "Unchanged · no symbol matches"
                    _rows.append({"File": fname, "Updated": float(count),
                                  "Status": status})
                render_table_panel(
                    pd.DataFrame(_rows), "sync-results",
                    context=f"{ok} of {n_templates} read · "
                            f"{counted(total_updated, 'order')} updated"
                            + (f" · {total_skipped_zero} below one share"
                               if total_skipped_zero else ""),
                    show_index=False, label_col="File",
                    col_precision={"Updated": 0},
                    max_height=320,
                )
                render_notice_rail(_sync_notices(results, _sync_repeats(synced, qty_map), _absent if synced else [], _kept))
                _ready = [(_i, fname, payload) for _i, (fname, payload, _c, _s, err) in enumerate(results)
                          if payload is not None and err is None and _c > 0]
                if _ready:
                    with panel("broker-files", context=f"{counted(len(_ready), 'file')} to import"), \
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
                'symbol &rarr; units &rarr; quantity'
                '</div>'
            '</div>'
            '<div class="intel-method-lede">'
                'Every buy order whose symbol is in this book gets the book&rsquo;s units as its quantity. Nothing is '
                'sent to your broker: you import the new files yourself.'
            '</div>'
            '<div class="intel-method-grid">'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">What it reads</div>'
                    '<div class="tile-body">'
                        'The symbols and units on the Holdings page, and the order files you upload.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">What it changes</div>'
                    '<div class="tile-body">'
                        'The quantity of each buy order whose symbol matches a holding with at least one unit.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">What it leaves alone</div>'
                    '<div class="tile-body">'
                        'Sell orders, names outside this book, and holdings below one share. They keep the quantity '
                        'already in the file.'
                    '</div>'
                '</div>'

                '<div class="intel-method-tile">'
                    '<div class="tile-label">What you get</div>'
                    '<div class="tile-body">'
                        'One new file for each you upload, named <code>updated_</code> and the old name. Your own '
                        'files are not changed.'
                    '</div>'
                '</div>'

            '</div>'
        '</div>'
    )
    st.markdown(method_html, unsafe_allow_html=True)
