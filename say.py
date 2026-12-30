"""How the pages say a figure: on its own side of a line, with a colour only where there is a gain or a loss."""
from __future__ import annotations

import html

import numpy as np


def places(x: float, limits, dp: int) -> int:
    """The decimals that keep ``x`` on its own side of every limit: a trend of 0.996 is below 1, and printed "1.00"."""
    for d in range(dp, dp + 4):
        if not any(round(float(x), d) == limit != float(x) for limit in limits):
            return d
    return dp + 4


def near(x, limits=(0,), dp: int = 2, sign: bool = True) -> str:
    """``x`` with a typographic minus, and more decimals where rounding would put it on a limit it has not reached."""
    if x is None or not np.isfinite(x):
        return "—"
    s = f"{float(x):{'+' if sign else ''}.{places(x, limits, dp)}f}"
    return (s.lstrip("+-") if float(s) == 0 else s).replace("-", "−")


def tone(x, dp: int = 1) -> str:
    """Green above zero and red below it, for a share shown as a percentage: one that reads 0.0% takes neither."""
    if x is None or not np.isfinite(x) or round(100 * float(x), dp) == 0:
        return "neutral"
    return "success" if x > 0 else "danger"


def glossary(defs: "dict[str, str]") -> str:
    """``{term: explanation}`` as the definition list at the foot of a panel."""
    import ui.components as ui
    if not defs:
        return ""
    return ('<div class="panel-specs glossary">' + "".join(
        f'<div class="lookback-row"><span class="lbl">{html.escape(str(k))}</span>'
        f'<span class="val">{ui._glue(html.escape(str(v)))}</span></div>'
        for k, v in defs.items()) + "</div>")
