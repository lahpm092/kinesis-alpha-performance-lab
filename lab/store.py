"""The store, read side and write side, kept to what the stages need.

Profiles live at ``store/players/<pid>.json`` (``index.json`` is the roster
grid, not a profile). Writes are atomic: tempfile in the target directory,
then ``os.replace``, so a concurrent reader never sees a half-written file.

Paths are resolved through :mod:`lab.config` at call time so tests can point
the whole module at a temporary store.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from . import config


def read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path | str, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def players_dir() -> Path:
    return config.STORE / "players"


def _load_profile(path: Path) -> dict:
    profile = read_json(path)
    # The stages address a profile by profile["id"]; tolerate files that carry
    # "pid" instead, or nothing, in which case the filename is the id.
    profile.setdefault("id", profile.get("pid") or path.stem)
    return profile


def list_players() -> list[dict]:
    d = players_dir()
    if not d.is_dir():
        return []
    return [_load_profile(p) for p in sorted(d.glob("*.json"))
            if p.name != "index.json"]


def get_player(pid: str) -> dict | None:
    path = players_dir() / f"{pid}.json"
    if not path.is_file():
        return None
    return _load_profile(path)


def settings() -> dict:
    """Operator overrides (``store/settings.json``). Absent file = all defaults."""
    path = config.STORE / "settings.json"
    if not path.is_file():
        return {}
    return read_json(path)
