"""quarantine-files: roher output landet nie im kontext und nie in der sqlite,
nur als file unter $XDG_STATE_HOME/pyrate/guardian/{sha256[:16]}.txt (0600).

fester pfad außerhalb ALLER sandbox-grants: das tool-output-dir ist ro freigegeben
(spool-files), ~/.local/share/pyrate ist bei subagents rw freigegeben (db) – läge
guardian/ in einem davon, könnte der agent (bash/read) die quarantine selbst lesen.

bei gespoolten outputs (bash/mcp >50kb) wird der spool per adopt_spool() komplett
verschoben (os.replace, fallback kopieren+löschen bei cross-device) – nicht kopiert
und abgeschnitten. der hash wird per stream über die datei gebildet.
release durch den user (tui) liest das file wieder ein."""

import hashlib
import os
import re
import shutil
from pathlib import Path

_HASH_RE = re.compile(r"[0-9a-f]{8,64}")


def state_dir():
    """XDG_STATE_HOME/pyrate – nicht vom sandbox granted (weder ro noch rw)."""
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "pyrate"


def quarantine_dir():
    return state_dir() / "guardian"


def hash_text(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def hash_file(path):
    """sha256 einer datei per stream (spool kann 100MB haben)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(text):
    """text in die quarantine schreiben (idempotent pro hash). → (path, sha256-full)."""
    d = quarantine_dir()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    h = hash_text(text)
    path = d / f"{h[:16]}.txt"
    if not path.exists():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    return path, h


def adopt_spool(spool_path):
    """spool-datei komplett in die quarantine verschieben (os.replace; EXDEV → shutil.move,
    der kopiert + löscht). hash per stream VOR dem move. → (path, sha256-full).
    kollision (gleicher hash schon da) → spool löschen, vorhandene datei nehmen."""
    spool = Path(spool_path)
    h = hash_file(spool)
    d = quarantine_dir()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = d / f"{h[:16]}.txt"
    if path.exists():
        try:
            spool.unlink()
        except OSError:
            pass
        return path, h
    try:
        os.replace(spool, path)  # gleicher fs: atomar, nix kopiert
    except OSError:
        shutil.move(str(spool), str(path))  # cross-device: kopieren + original löschen
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path, h


def load(hash16):
    """user-release: file zum hash-prefix lesen. → text oder None.
    hash validiert (hex, 8-64 zeichen) – ein leerer/zu kurzer string matcht sonst alles.
    dateinamen sind hash[:16] – ein voller 64-char-hash aus der db wird entsprechend gekürzt."""
    h = str(hash16 or "").strip().lower()
    if not _HASH_RE.fullmatch(h):
        return None
    h = h[:16]
    d = quarantine_dir()
    if not d.is_dir():
        return None
    for f in sorted(d.iterdir()):
        if f.is_file() and f.name.startswith(h) and f.name.endswith(".txt"):
            try:
                return f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
    return None
