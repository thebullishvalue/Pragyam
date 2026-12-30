#!/usr/bin/env python3
"""What an app says, read from its code (standards.md §8 and §25): messages, headings, cards, help texts.

    python words.py <app dir> [...]      # each line is a candidate: read it beside the code before changing it
    python words.py --count <app dir> [...]      # one row an app

A word can be found by a script; whether it is TRUE cannot. The list --say prints is for that: every text with its place.
"""
from __future__ import annotations

import ast
import re
import sys
from collections import Counter
from pathlib import Path

SKIP = {".claude", ".git", "tests", "studies", "research", "scripts", "tools", "venv", ".venv", "docs", "intel", "cli.py", "__main__.py"}
MESSAGE = {"form_error", "form_warning", "set_notification", "say_here", "post_notice", "done_strip", "error", "warning", "success", "info", "toast",
           "render_note", "render_control_hint", "render_empty_state", "render_section_header", "render_warning_box", "render_info_box",
           "render_chart_error", "caption", "attempt"}
TITLED = {"render_empty_state", "render_section_header", "render_sub_header"}
INPUTS = {"selectbox", "number_input", "text_input", "date_input", "multiselect", "text_area", "slider", "select_slider"}
SHORT = re.compile(r"\b(Acct|WA|CF|ELY|YTC|Avg|avg|Mac|Mod|Freq|Inc|Qty|Amt|Txns?|Pct|Chg|Vol|Wt|Ret|Cum|Std|Dev|Num|Curr|Prev|Max DD|MDD)\b|\bTop-\d|≠")
PROGRAM = re.compile(r"\b(metadata|dataframe|traceback|exception|NaN|null|JSON|cache|parse[ds]?|fetch(ed|ing)?|invalid|Insufficient|schema|payload|"
                     r"row cap|widget|session state)\b")
FAILED = re.compile(r"((failed|not added|not saved|rejected|error|could not [a-z ]+)[:—-]? *)\{\}\.?$", re.I)


def text(n: ast.AST) -> str:
    if isinstance(n, ast.Constant):
        return n.value if isinstance(n.value, str) else ""
    if isinstance(n, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in n.values)
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
        return text(n.left) + text(n.right)
    if isinstance(n, ast.IfExp):
        return text(n.body) or text(n.orelse)
    return "{}"


def name(f: ast.AST) -> str:
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


def read(src: str):
    """(line, kind, text) for each text a reader sees: message, title, card, heading, help; and (line, "no help", label)."""
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call):
            f, kw = name(n.func), {k.arg: k.value for k in n.keywords}
            on = getattr(getattr(n.func, "value", None), "id", "")
            if f in MESSAGE and on not in ("console", "logger", "log", "logging", "_log", "LOG", "out", "self", "np", "warnings"):
                for i, a in enumerate(n.args):
                    if text(a).strip("{} "):
                        yield n.lineno, "title" if f in TITLED and not i else "message", text(a)
            if f in INPUTS and n.args and text(n.args[0]) and "help" not in kw and None not in kw:
                yield n.lineno, "no help", text(n.args[0])
            for k in ("help", "tooltip"):
                if k in kw and text(kw[k]).strip("{} "):
                    yield kw[k].lineno, "help", text(kw[k])
            for k in ("col_labels", "heads"):
                for v in getattr(kw.get(k), "values", None) or getattr(kw.get(k), "elts", None) or []:
                    if text(v).strip("{} "):
                        yield v.lineno, "heading", text(v)
        if isinstance(n, ast.Call) and name(n.func) == "render_metric_card":
            for a in n.args[:1]:
                yield a.lineno, "card", text(a)
        if isinstance(n, ast.Dict):
            got = {k.value: v for k, v in zip(n.keys, n.values) if isinstance(k, ast.Constant)}
            if {"label", "value"} <= set(got):
                for k in ("label", "subtext"):
                    if k in got and text(got[k]).strip("{} "):
                        yield got[k].lineno, "card", text(got[k])
            if "tooltip" in got and text(got["tooltip"]).strip("{} "):
                yield got["tooltip"].lineno, "help", text(got["tooltip"])


def fault(kind: str, t: str) -> "str | None":
    if kind in ("message", "title") and re.search(r"[A-Za-z)}]!(\s|$)", t):
        return "an exclamation mark"
    if kind == "message" and FAILED.search(t):
        return "a program's error for a message"
    if kind == "title" and re.search(r"[a-z]\.$", t):
        return "a heading with a full stop"
    if kind == "help" and len(t.split()) > 9 and not re.search(r"[.?!)}”\"]\s*(</\w+>)?$", t.rstrip()):
        return "a help text of a sentence or more with no full stop"
    if re.search(r"\w → [A-Z][a-z]", t) and re.search(r"\b(under|see|open|go to|in|on)\b", t, re.I) and kind == "message":
        return "a page named with an arrow"
    if kind in ("card", "heading") and SHORT.search(t):
        return "a short form"
    if kind in ("message", "title", "help", "card") and PROGRAM.search(t) and " " in t.strip():
        return "a word of the program"
    return None


def main(argv: "list[str]") -> int:
    count, say = "--count" in argv, "--say" in argv
    for app in (Path(a) for a in argv if not a.startswith("--")):
        seen, found, bare = Counter(), Counter(), []
        for f in sorted(app.rglob("*.py")):
            if SKIP & set(f.relative_to(app).parts):
                continue
            for line, kind, t in read(f.read_text(encoding="utf-8", errors="replace")):
                if kind == "no help":
                    bare.append(t)
                    if not say:
                        continue
                else:
                    seen[kind] += 1
                why = None if kind == "no help" else fault(kind, t)
                found[why] += why is not None
                if say or (why and not count):
                    print(f"{f.relative_to(app)}:{line}  {kind if say else why}: {' '.join(t.split())[:170]}")
        found.pop(None, None)
        print(f"== {app.name}: read {sum(seen.values())} texts ({', '.join(f'{v} {k}' for k, v in seen.items())}); "
              f"{sum(found.values())} to look at; {len(bare)} inputs with no help" + ("".join(f"\n     {v:>3}  {k}" for k, v in found.most_common()) if count else ""))
        if not seen:
            print("   NOTHING READ: wrong folder, or this app names its helpers differently")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
