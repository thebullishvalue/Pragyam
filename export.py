"""
PRAGYAM — The book as a file.

Two files, both built from what is on screen and nothing else: the holdings as CSV, and a workbook that keeps the
holdings together with the settings, the caveats, the regime and the other styles' books, so the book can be checked by
someone who never opens the app.

Author: @thebullishvalue
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from nco import METHOD_SPECS
from ui.shared import REGIME_FACTOR_ORDER, num, quote_symbol
from ui.theme import PRODUCT_NAME, VERSION

_NUMBERS = {                       # column: (source, scale)
    "Units": ("units", 1.0), "Price": ("price", 1.0), "Value": ("value", 1.0), "Weight %": ("weightage_pct", 1.0),
    "Risk share %": ("risk_contribution", 100.0), "Volatility %": ("volatility", 100.0),
    "Correlation to book": ("corr_to_book", 1.0), "Group": ("cluster", 1.0),
}


def _safe(value: Any) -> Any:
    """Text a spreadsheet would run as a formula, made plain text. Symbols can come from an uploaded file."""
    return f"'{value}" if isinstance(value, str) and value[:1] in "=+-@\t\r" else value


def holdings_frame(portfolio: pd.DataFrame) -> pd.DataFrame:
    """The holdings, largest first, with every number as a number."""
    p = portfolio.sort_values("weightage_pct", ascending=False)
    out = pd.DataFrame({"Symbol": [_safe(str(s)) for s in p["symbol"]]})
    for name, (source, scale) in _NUMBERS.items():
        if source in p.columns:
            out[name] = (pd.to_numeric(p[source], errors="coerce") * scale).round(6).to_numpy()
    return out


def holdings_csv(portfolio: pd.DataFrame) -> bytes:
    """UTF-8 with a mark, so Excel opens it with the right characters."""
    return holdings_frame(portfolio).to_csv(index=False).encode("utf-8-sig")


def file_name(ctx: Mapping[str, Any], ext: str) -> str:
    """pragyam_2026-06-01_erc_nifty-50.xlsx"""
    parts = [PRODUCT_NAME, str(ctx.get("anchor_date") or ""), str(ctx.get("curation") or ""),
             str(ctx.get("selected_index") or ctx.get("universe") or "")]
    if ctx.get("universe") == "Custom List":
        parts[-1] = "custom list"
    return "_".join(re.sub(r"[^a-z0-9]+", "-", p.lower()).strip("-") for p in parts if p) + f".{ext}"


def _summary(portfolio: pd.DataFrame, ctx: Mapping[str, Any], spec: Mapping[str, Any], priced_on: Any) -> List[tuple]:
    at: Dict[Any, Any] = portfolio.attrs
    capital, value = num(ctx.get("capital")), float(portfolio["value"].sum())
    universe = " · ".join(str(x) for x in (ctx.get("universe"), ctx.get("selected_index")) if x)
    vol, conc = num(at.get("nco_port_vol_ann")), num(at.get("nco_rc_concentration"))
    made = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    return [
        ("Analysis date", str(ctx.get("anchor_date") or "")),
        ("Prices as of", str(priced_on or "")),
        ("Style", str(spec.get("label", ""))),
        ("How it weighs", str(spec.get("formula", ""))),
        ("Universe", universe),
        ("Amounts in", {"₹": "Indian rupees", "$": "US dollars"}.get(quote_symbol(ctx), "each price's own currency")),
        ("Capital", capital),
        ("Deployed", value),
        ("Cash", capital - value if capital is not None else None),
        ("Holdings", len(portfolio)),
        ("Holdings asked for", ctx.get("num_positions")),
        ("Expected volatility, % a year", vol * 100 if vol is not None else None),
        ("Largest risk share, times an equal share", conc),
        ("Market regime (context only)", str(ctx.get("regime_name") or "").replace("_", " ").title()),
        ("Made by", f"{PRODUCT_NAME} {VERSION}, {made:%Y-%m-%d %H:%M} IST"),
        ("Note", "Not investment advice. Prices are daily closes from Yahoo Finance."),
    ]


def workbook(portfolio: pd.DataFrame, ctx: Mapping[str, Any], regime: Mapping[str, Any],
             notices: List[dict], spec: Mapping[str, Any], priced_on: Optional[Any] = None) -> bytes:
    """Five sheets: Summary, Holdings, Notes, Regime, Other styles."""
    import html as _html

    factors = regime.get("factors") or {}
    peers = ctx.get("peers") or {}
    sheets: Dict[str, pd.DataFrame] = {
        "Summary": pd.DataFrame(_summary(portfolio, ctx, spec, priced_on), columns=["Item", "Value"]),
        "Holdings": holdings_frame(portfolio),
        "Notes": pd.DataFrame([(n.get("title", ""), _html.unescape(re.sub(r"<[^>]+>", "", n.get("body", ""))))
                               for n in notices if not n.get("scope")] or [("None", "Nothing limited this book.")],
                              columns=["Note", "Detail"]),
        "Regime": pd.DataFrame(
            [("Composite", num(regime.get("composite_score")), str(regime.get("regime", "")).replace("_", " ").title())]
            + [(label, num((factors.get(key) or {}).get("score")),
                str((factors.get(key) or {}).get(word, "")).replace("_", " ").lower())
               for key, label, word in REGIME_FACTOR_ORDER], columns=["Factor", "Score, −2 to +2", "Reading"]),
    }
    if peers:
        sheets["Other styles"] = pd.concat(
            [pd.DataFrame({"Style": str(METHOD_SPECS.get(code, {}).get("label") or code), "Symbol": [_safe(str(s)) for s in b["symbol"]],
                           "Units": b["units"], "Value": b["value"], "Weight %": b["weightage_pct"]})
             for code, b in peers.items()], ignore_index=True)

    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        for name, frame in sheets.items():
            frame.to_excel(xl, sheet_name=name, index=False)
            ws = xl.sheets[name]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font, cell.fill = Font(bold=True), PatternFill("solid", fgColor="E2E7EE")
            for i, col in enumerate(frame.columns, 1):
                longest = max([len(str(col))] + [len(str(v)) for v in frame[col]])
                ws.column_dimensions[get_column_letter(i)].width = min(max(longest, 9) + 2, 90)
                fmt = "#,##0" if col in ("Units", "Value", "Group") else "#,##0.00"
                for row in range(2, len(frame) + 2):
                    cell = ws.cell(row=row, column=i)
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = "#,##0" if isinstance(cell.value, int) and name == "Summary" else fmt
                    elif col == "Detail" or name == "Summary":
                        cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left")
    return buf.getvalue()
