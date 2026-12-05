"""Recently used and favorite prompts, shared by all documents.

Every generation records the prompts it used (the main prompt and the region prompts). Favorites
are kept until they are removed, recent prompts only up to `max_recent`. Stored as JSON in the
user data folder.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..qt.QtCore import QObject, pyqtSignal
from ..util import client_logger as log
from ..util import user_data_dir


class PromptHistory(QObject):
    changed = pyqtSignal()

    max_recent = 40

    def __init__(self, path: Path | None = None):
        super().__init__()
        self._path = path
        self.recent: list[str] = []
        self.favorites: list[str] = []
        self._load()

    def add(self, *prompts: str):
        """Record prompts which were used for a generation, the newest first."""
        changed = False
        for text in reversed([p.strip() for p in prompts]):
            if not text:
                continue
            if self.recent and self.recent[0] == text:
                continue
            if text in self.recent:
                self.recent.remove(text)
            self.recent.insert(0, text)
            changed = True
        if changed:
            del self.recent[self.max_recent :]
            self._save()

    def is_favorite(self, text: str):
        return text.strip() in self.favorites

    def set_favorite(self, text: str, favorite: bool):
        text = text.strip()
        if not text or favorite == (text in self.favorites):
            return
        if favorite:
            self.favorites.insert(0, text)
        else:
            self.favorites.remove(text)
        self._save()

    def remove(self, text: str):
        text = text.strip()
        removed = False
        for items in (self.recent, self.favorites):
            if text in items:
                items.remove(text)
                removed = True
        if removed:
            self._save()

    def clear_recent(self):
        if self.recent:
            self.recent.clear()
            self._save()

    def _load(self):
        if self._path is None or not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self.recent = [s for s in data.get("recent", []) if isinstance(s, str)]
            self.recent = self.recent[: self.max_recent]
            self.favorites = [s for s in data.get("favorites", []) if isinstance(s, str)]
        except Exception as e:
            log.warning(f"Could not read prompt history {self._path}: {e}")

    def _save(self):
        self.changed.emit()
        if self._path is None:
            return
        try:
            data = {"favorites": self.favorites, "recent": self.recent}
            self._path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(data, indent=1, ensure_ascii=False)
            self._path.write_text(text, encoding="utf-8")
        except Exception as e:
            log.warning(f"Could not save prompt history {self._path}: {e}")


_instance: PromptHistory | None = None


def prompt_history():
    global _instance
    if _instance is None:
        _instance = PromptHistory(user_data_dir / "prompt_history.json")
    return _instance


def menu_label(text: str, length=60):
    """One line of the prompt, short enough for a menu."""
    line = " ".join(text.split())
    if len(line) > length:
        line = line[: length - 1].rstrip() + "…"
    return line.replace("&", "&&")
