"""Parivar drift check: is the family's shared code still shared? Read-only; needs no server.

    python drift.py [root] [--ref origin/main]      root holds the twelve clones (default /home/user)

DRIFT = something that must match and does not (exit 1). info = members legitimately differ here today;
read it when auditing that member. Repos that are not cloned are listed as MISSING, never as clean.
"""
import ast, collections, hashlib, re, subprocess, sys

APPS = {  # app: (dir names tried, folder of the app, file holding VERSION)
    "Tattva": (("tattva", "Tattva"), "", "core/config.py"),
    "Nishkarsh": (("Nishkarsh", "nishkarsh"), "", "core/config.py"),
    "Arthagati": (("arthagati", "Arthagati"), "", "config.py"),
    "Vyapti": (("vyapti", "Vyapti"), "", "breadth/__init__.py"),
    "Pragyam": (("pragyam", "Pragyam"), "", "ui/theme.py"),
    "Sanket": (("sanket", "Sanket"), "", "sanket.py"),
    "Vaaydo": (("vaaydo", "Vaaydo"), "", "app.py"),
    "Nivesa": (("nivesa", "Nivesa"), "", "core/config.py"),
    "Samhita": (("samhita", "Samhita"), "", "ui/theme.py"),
    "Swing": (("swing", "Swing"), "", "ui/theme.py"),
    "Terminal": (("indicator", "Indicator"), "terminal/", "ui/theme.py"),
    "Aarambh": (("aarambh", "Aarambh"), "", "aarambh/__init__.py"),
}
# One version everywhere (the Terminal has its own chart code and carries only the first three).
THEME_ALL = ["typographic_minus", "_install_typographic_minus", "_minus_chart_text"]
THEME = ["_chart_theme", "chart_color", "chart_rgba", "panel_bg", "grid_rgba", "chart_layout",
         "apply_default_hover", "_guard_sidebar_popovers", "_fmt_d3", "_zero_unsigned", "_is_2d",
         "_field_values", "_numeric_floats", "_has_negative", "fix_hover_formats", "_date_hover_format",
         "kept_choice", "keep_choice", "kept_appearance", "_page_guards"]
# Only the members that need them have these; where they are, they are one version.
SHARED = ["keep_view", "keep_day", "keep_pick", "keep_columns", "kept_columns"]
COMP = ["render_sub_header", "render_control_hint", "render_chip", "render_rail_readout",
        "render_info_box", "render_interpretation_card", "_is_numeric_text"]
# Scripts and patterns held in constants: a function check does not see them.
CONSTS = {"ui/theme.py": ["_TURN_GUARD_JS", "_POPOVER_GUARD_JS", "_TOUCH_GUARD_JS"], "ui/components.py": ["_SIGNED", "_NONZERO"]}
# Members differ here on purpose or by history: reported, not failed.
INFO = {"ui/theme.py": ["inject_css", "_palette", "style_axes", "progress_bar"],
        "ui/components.py": ["_fmt_cell", "_glue", "_phrases", "render_chart_panel", "render_table_panel", "render_data_table",
                             "render_metric_card", "render_kpi_strip", "render_notice_rail", "render_note",
                             "render_section_header", "render_panel_header", "render_empty_state"]}

args = sys.argv[1:]
ref = args[args.index("--ref") + 1] if "--ref" in args else None
root = next((a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--ref")), "/home/user")
drift = 0


def fail(msg):
    global drift
    drift += 1
    print("DRIFT ", msg)


def read(d, path):
    """The file as bytes: from the working tree, or from --ref. None if it is not there."""
    if ref:
        r = subprocess.run(["git", "-C", f"{root}/{d}", "show", f"{ref}:{path}"], capture_output=True)
        return r.stdout if r.returncode == 0 else None
    try:
        with open(f"{root}/{d}/{path}", "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def funcs(src):
    """Function name -> hash of its code, docstrings and comments left out."""
    out = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef):
            for x in ast.walk(n):
                if isinstance(x, ast.FunctionDef) and isinstance(x.body[0], ast.Expr) and isinstance(x.body[0].value, ast.Constant):
                    x.body = x.body[1:] or [ast.Pass()]
            out[n.name] = hashlib.md5(ast.dump(n).encode()).hexdigest()[:6]
    return out


def compare(label, per_app, must=True):
    groups = collections.defaultdict(list)
    for app, v in per_app.items():
        groups[v].append(app)
    if len(groups) > 1:
        ranked = sorted(groups.values(), key=len, reverse=True)
        text = f"{label}: {len(groups)} versions; {len(ranked[0])} agree, apart: " + " | ".join(", ".join(g) for g in ranked[1:])
        fail(text) if must else print("info  ", text)


found = {}
for app, (dirs, sub, ver) in APPS.items():
    d = next((x for x in dirs if read(x, sub + "ui/theme.css") is not None), None)
    if d:
        found[app] = (d, sub, ver)
    else:
        print("MISSING", app, "is not cloned under", root)

block, blocks, fn, num = {}, {}, collections.defaultdict(dict), {}
consts = collections.defaultdict(dict)
for app, (d, sub, ver) in found.items():
    css = read(d, sub + "ui/theme.css")
    crlf, lf = css.count(b"\r\n"), css.count(b"\n") - css.count(b"\r\n")
    want = {"Pragyam": lf == 0, "Vaaydo": crlf > 0 and lf > 0}.get(app, crlf == 0)
    if not want:
        fail(f"{app}: theme.css line endings changed (CRLF {crlf}, LF {lf})")
    text = css.decode("utf8").replace("\r\n", "\n")
    # A weight that no loaded face covers is drawn as the nearest one (standards.md §9).
    asked = {int(w) for w in re.findall(r"font(?:-weight)?: *([1-9]\d\d)\b(?! \d)", text)}
    for face in ("Inter", "JetBrains Mono"):
        spans = [(int(a), int(b)) for a, b in re.findall(rf"family={face.replace(' ', '[+]')}:wght@(\d+)\.\.(\d+)", text)
                 + re.findall(rf"font-family: '{face}'; font-weight: (\d+) (\d+)", text)]
        bare = sorted(w for w in asked if not any(a <= w <= b for a, b in spans))
        if bare:
            fail(f"{app}: {face} is asked for at {bare}, which no loaded range covers")
    if "/* end of SIGNS */" not in text:
        fail(f"{app}: theme.css has no SIGNS block, so each device draws \u20b9 and \u25b2 in its own font")
    at = text.find("FIDELITY — measured")
    blocks[app] = text[at:] if at >= 0 else ""
    block[app] = hashlib.md5(text[at:].encode()).hexdigest()[:6] if at >= 0 else "absent"
    for f in ("ui/theme.py", "ui/components.py"):
        src = read(d, sub + f).decode("utf8").replace("\r\n", "\n")
        for name, h in funcs(src).items():
            fn[(f, name)][app] = h
        for n in ast.parse(src).body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in CONSTS[f]:
                consts[n.targets[0].id][app] = hashlib.md5(ast.dump(n.value).encode()).hexdigest()[:6]
        m = re.search(r"^_NUM = (.+)$", src, re.M)
        if m:
            num[app] = m[1]
    v = re.search(r"""^\s*(?:__version__|VERSION)\s*(?::\s*str\s*)?=\s*["']v?([\d.]+)["']""", (read(d, sub + ver) or b"").decode("utf8"), re.M)
    badge = re.search(r"version-v?([\d.]+)-", (read(d, "README.md") or b"").decode("utf8"))
    log = re.search(r"^## \[(?:Terminal )?v?(\d[\d.]*)\]", (read(d, "CHANGELOG.md") or b"").decode("utf8"), re.M)
    got = [x[1] if x else "?" for x in (v, badge, log)]
    if app == "Terminal":       # its changelog also carries the Pine script's own releases
        t = re.search(r"^## \[Terminal ([\d.]+)\]", read(d, "CHANGELOG.md").decode("utf8"), re.M)
        got[2] = t[1] if t else "?"
    if len(set(got)) > 1 or "?" in got:
        fail(f"{app}: version {got[0]}, README badge {got[1]}, newest changelog entry {got[2]}")
    cfg = (read(d, sub + ".streamlit/config.toml") or read(d, ".streamlit/config.toml") or b"").decode("utf8")
    if re.search(r"^\s*\[theme\.(light|dark)\]", cfg, re.M):
        fail(f"{app}: config.toml has a [theme.light]/[theme.dark] section (native widgets then follow the viewer's OS)")
    if not re.search(r'^\s*toolbarMode\s*=\s*"(minimal|viewer)"', cfg, re.M):
        fail(f"{app}: Streamlit's Deploy button and menu are not hidden (toolbarMode)")
    req = (read(d, sub + "requirements.txt") or read(d, "requirements.txt") or b"").decode("utf8")
    if not re.search(r"^streamlit==", req, re.M):
        fail(f"{app}: streamlit is not pinned exactly (the minus filter hooks a Streamlit internal)")

# The log and the loading of the code (standards.md §23, §24): one file everywhere, but for the console's import line.
def alike(label, tries, but=()):
    got = {}
    for app, (d, sub, _v) in found.items():
        src = next((x for x in (read(d, sub + t) for t in tries) if x is not None), None)
        if src is None:
            if app not in but:
                fail(f"{app}: no {label}")
            continue
        text = re.sub(r"^(from \S+ )?import .*(logger_config|logger|console).*$", "", src.decode("utf8").replace("\r\n", "\n"), flags=re.M)
        got[app] = hashlib.md5(re.sub(r"^from \S*logger\S* import .*$", "", text, flags=re.M).encode()).hexdigest()[:6]
    compare(label, got)


alike("logger_config.py", ("core/logger_config.py", "logger_config.py", "vaaydo/logger_config.py", "logger.py"))
alike("ui/usage.py", ("ui/usage.py",))
alike("tests/test_log.py", ("tests/test_log.py",))
alike("boot.py", ("boot.py",), but=("Samhita",))
alike("tests/test_boot.py", ("tests/test_boot.py",), but=("Samhita",))
for app, (d, sub, _v) in found.items():
    for cfg in {x for x in (sub + ".streamlit/config.toml", ".streamlit/config.toml") if read(d, x)}:      # Streamlit Cloud reads the repo root's
        if app != "Samhita" and not re.search(r'^\s*folderWatchBlacklist\s*=\s*\["\*\*"\]', read(d, cfg).decode("utf8"), re.M):
            fail(f"{app}, {cfg}: Streamlit's watcher is left on our modules (folderWatchBlacklist): pages fail while the app is updated")

compare("theme.css FIDELITY block", block)
# Say what differs, so a member's improvement can be told from a stray edit.
usual = collections.Counter(block.values()).most_common(1)[0][0] if block else None
base = next((a for a in found if block[a] == usual), None)
for app in found:
    if block[app] != usual:
        cut = [set(x.strip() for x in blocks[a].splitlines() if x.strip()) for a in (base, app)]
        print(f"        {app}: {len(cut[1] - cut[0])} lines of its own, {len(cut[0] - cut[1])} of the family's missing (standards.md §17 lists the known ones)")
for name in [c for cs in CONSTS.values() for c in cs]:
    lack = [a for a in found if a not in consts[name] and not (a == "Terminal" and name not in ("_TURN_GUARD_JS", "_TOUCH_GUARD_JS"))]
    if lack:
        fail(f"{name}: absent in {', '.join(lack)}")
    compare(name, consts[name])
for name in THEME_ALL + THEME + COMP:
    f = "ui/components.py" if name in COMP else "ui/theme.py"
    have = fn[(f, name)]
    lack = [a for a in found if a not in have and not (a == "Terminal" and name not in THEME_ALL)]
    if lack:
        fail(f"{name}: absent in {', '.join(lack)}")
    compare(name, have)
for name in SHARED:
    compare(name, fn[("ui/theme.py", name)])
compare("components._NUM (which text counts as a number)", num, must=False)
for f, names in INFO.items():
    for name in names:
        compare(name, fn[(f, name)], must=False)
print(f"{len(found)} of {len(APPS)} members read{' at ' + ref if ref else ''}; {drift} drift")
sys.exit(1 if drift or not found else 0)
