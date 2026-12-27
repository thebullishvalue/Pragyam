"""The app's code is read whole, also while the app is being updated (boot.py)."""

import importlib.util
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

BOOT = Path(__file__).resolve().parents[1] / "boot.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A small app of two modules, with its own copy of boot.py and a clean process memory."""
    (tmp_path / "bootcopy.py").write_text(BOOT.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    held = sys.modules.pop("_parivar_boot", None)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    def write(value):
        for name, body in (("zz_low", f"VALUE = {value}"), ("zz_high", "from zz_low import VALUE as SEEN")):
            (tmp_path / f"{name}.py").write_text(textwrap.dedent(body), encoding="utf-8")
        time.sleep(0.01)
    write(1)
    importlib.invalidate_caches()
    import bootcopy
    yield tmp_path, bootcopy, write
    for n in ("zz_low", "zz_high", "bootcopy", "_parivar_boot"):
        sys.modules.pop(n, None)
    if held is not None:
        sys.modules["_parivar_boot"] = held


def _page(boot):
    for attempt in boot.attempts():
        with attempt:
            import zz_high
            import zz_low
    return zz_low.VALUE, zz_high.SEEN


def test_changed_files_are_read_together(app):
    _dir, boot, write = app
    assert _page(boot) == (1, 1) and _page(boot) == (1, 1) and boot.updates() == 0
    write(22)
    assert _page(boot) == (22, 22) and boot.updates() == 1          # with no file watcher at all


def test_a_folder_without_an_init_does_not_keep_the_old_module(app):
    folder, boot, _write = app
    (folder / "zz_pack").mkdir()

    def page():
        for attempt in boot.attempts():
            with attempt:
                from zz_pack import part
        return part.VALUE
    try:
        for value in (1, 222):
            (folder / "zz_pack" / "part.py").write_text(f"VALUE = {value}", encoding="utf-8")
            importlib.invalidate_caches()
            assert page() == value
    finally:
        for n in ("zz_pack", "zz_pack.part"):
            sys.modules.pop(n, None)


def test_the_update_that_brings_boot_reads_what_was_loaded_before_it(app):
    _dir, boot, write = app
    import zz_high  # noqa: F401 - as the version without boot.py loaded it
    write(44)
    assert _page(boot) == (44, 44)


def test_a_reading_that_never_held_is_not_the_last(app, monkeypatch):
    """Files that change through every try: the page is drawn with what was read, and the next one reads again."""
    _dir, boot, write = app
    with monkeypatch.context() as m:
        m.setattr(boot.time, "sleep", lambda _s: None)
        m.setattr(boot._Attempt, "_held", lambda self: False)
        assert _page(boot) == (1, 1)
    write(55)
    assert _page(boot) == (55, 55)


def test_a_module_gone_from_under_the_reading_starts_it_again(app):
    _dir, boot, _write = app
    tries = 0
    for attempt in boot.attempts():
        with attempt:
            tries += 1
            import zz_low
            if tries < 3:
                raise KeyError("zz_low")
    assert tries == 3 and sys.modules["zz_low"] is zz_low


def test_what_is_wrong_for_good_is_raised_and_the_lock_is_free(app, monkeypatch):
    _dir, boot, _write = app
    slept = []
    monkeypatch.setattr(boot.time, "sleep", slept.append)
    with pytest.raises(ZeroDivisionError):
        for attempt in boot.attempts():
            with attempt:
                1 / 0
    assert len(slept) == 1                                  # seen twice with nothing changing: it is not the update
    free = []
    t = threading.Thread(target=lambda: free.append(boot._HOLD.lock.acquire(timeout=2)))
    t.start(), t.join()
    assert free == [True]


def test_pages_under_a_storm_of_unloading_all_draw(app):
    _dir, boot, write = app
    stop, wrong = threading.Event(), []

    def storm():
        while not stop.is_set():
            for _ in range(200):                # in bursts, as an update does it; with no rest a busy machine lost all sixteen tries
                for n in ("zz_low", "zz_high"):
                    sys.modules.pop(n, None)
                time.sleep(0.0002)
            time.sleep(0.1)

    def page():
        for _ in range(25):
            try:
                a, b = _page(boot)
                if a != b:
                    wrong.append((a, b))
            except Exception as e:  # noqa: BLE001
                wrong.append(repr(e))
    s = threading.Thread(target=storm)
    s.start()
    pages = [threading.Thread(target=page) for _ in range(4)]
    [p.start() for p in pages], [p.join() for p in pages]
    stop.set(), s.join()
    assert wrong == []


def test_kept_outlives_a_reading_and_boot_is_not_watched(app):
    _dir, boot, write = app
    box = boot.kept("box", dict)
    box["waiting"] = 1
    write(3)
    _page(boot)
    assert boot.kept("box", dict) is box
    assert not hasattr(boot, "__file__") and boot.__spec__.origin is None


def test_the_entry_script_loads_through_boot():
    import ast
    root = BOOT.parent
    entries = [f for f in root.glob("*.py") if "boot.attempts()" in f.read_text(encoding="utf-8") and f.name != "boot.py"]
    assert len(entries) == 1 and entries[0].read_text(encoding="utf-8").count("boot.attempts()") == 1
    for n in ast.parse(entries[0].read_text(encoding="utf-8")).body:         # not one of ours outside it
        for name in ([a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []):
            top = name.split(".")[0]
            assert top == "boot" or not ((root / f"{top}.py").exists() or (root / top).is_dir()), f"{entries[0].name}:{n.lineno} {name}"
