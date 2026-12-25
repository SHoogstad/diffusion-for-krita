"""Character sheet: characters and styles which are used again and again.

Each entry has a name, a description, optional LoRAs and an optional reference layer. Writing
`@Name` in a prompt (the main prompt, a region prompt or an inpaint prompt) puts the entry in:
the name and its description, the LoRAs, and the reference layer as a reference picture
(`<layer:name>`, which edit models get as a numbered picture and other models as a reference
control). Entries marked "every prompt" are added to all prompts without being mentioned, eg. a
style or a setting.

The entries (name, description, LoRAs) are shared by all documents and stored in the user data
folder. How a document uses them (reference layer, every prompt, enabled) is stored in the document,
together with a copy of the entries it uses, so it also works on another computer.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..backend.api import ConditioningInput
from ..backend.resources import Arch
from ..qt.QtCore import QObject, pyqtSignal
from ..util import client_logger as log
from ..util import user_data_dir
from .properties import ObservableProperties, Property, deserialize, serialize


class SharedCharacter(QObject, ObservableProperties):
    """The part of a character which is the same in all documents."""

    name = Property("", persist=True)
    description = Property("", persist=True)
    loras = Property("", persist=True)  # eg. "<lora:gina_v2:0.8>"

    name_changed = pyqtSignal(str)
    description_changed = pyqtSignal(str)
    loras_changed = pyqtSignal(str)
    modified = pyqtSignal(QObject, str)

    def __init__(self, name: str = "", description: str = "", loras: str = ""):
        super().__init__()
        self.name = name
        self.description = description
        self.loras = loras


class CharacterLibrary(QObject):
    """The characters of all documents. Changes are saved immediately if there is a path."""

    added = pyqtSignal(SharedCharacter)
    removed = pyqtSignal(SharedCharacter)

    _instance: CharacterLibrary | None = None

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = CharacterLibrary(user_data_dir / "characters.json")
        return cls._instance

    def __init__(self, path: Path | None = None):
        super().__init__()
        self._path = path
        self._characters: list[SharedCharacter] = []
        self._load()

    def add(self, name: str = "", description: str = "", loras: str = ""):
        character = SharedCharacter(name or self.unique_name(), description, loras)
        character.modified.connect(self._save)
        self._characters.append(character)
        self._save()
        self.added.emit(character)
        return character

    def remove(self, character: SharedCharacter):
        if character in self._characters:
            self._characters.remove(character)
            self._save()
            self.removed.emit(character)

    def find(self, name: str):
        return _find(self._characters, name)

    def unique_name(self, base="Character", index=1):
        while self.find(f"{base} {index}"):
            index += 1
        return f"{base} {index}"

    def __iter__(self):
        return iter(self._characters)

    def __len__(self):
        return len(self._characters)

    def _load(self):
        if self._path is None or not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            for entry in data["characters"]:
                character = SharedCharacter()
                deserialize(character, entry)
                character.modified.connect(self._save)
                self._characters.append(character)
        except Exception as e:
            log.warning(f"Could not read characters from {self._path}: {e}")
            self._characters.clear()
            try:  # keep the file, it is written again on the next change
                os.replace(self._path, self._path.with_suffix(".json.broken"))
            except OSError as e:
                log.warning(f"Could not rename {self._path}: {e}")

    def _save(self, *args):
        if self._path is None:
            return
        try:
            data = {"version": 1, "characters": [serialize(c) for c in self._characters]}
            self._path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(data, indent=1, ensure_ascii=False)
            self._path.write_text(text, encoding="utf-8")
        except Exception as e:
            log.warning(f"Could not save characters to {self._path}: {e}")


class Character(QObject, ObservableProperties):
    """A character of the library and how one document uses it."""

    reference = Property("", persist=True)  # name of a layer with a picture of the character
    always = Property(False, persist=True)  # added to every prompt
    enabled = Property(True, persist=True)

    reference_changed = pyqtSignal(str)
    always_changed = pyqtSignal(bool)
    enabled_changed = pyqtSignal(bool)
    modified = pyqtSignal(QObject, str)

    def __init__(self, shared: SharedCharacter):
        super().__init__()
        self.shared = shared
        shared.modified.connect(self._forward_modified)

    def _forward_modified(self, obj: QObject, name: str):
        self.modified.emit(self, name)

    @property
    def name(self):
        return self.shared.name

    @name.setter
    def name(self, value: str):
        self.shared.name = value

    @property
    def description(self):
        return self.shared.description

    @description.setter
    def description(self, value: str):
        self.shared.description = value

    @property
    def loras(self):
        return self.shared.loras

    @loras.setter
    def loras(self, value: str):
        self.shared.loras = value

    @property
    def tag(self):
        return f"@{self.name.strip()}"

    def text(self, arch: Arch = Arch.auto, layer_names: Iterable[str] | None = None):
        """What a mention turns into: the name, its description, the reference layer and LoRAs."""
        name, description = self.name.strip(), " ".join(self.description.split())
        if description:
            # SD1.5/SDXL read "(text)" as emphasis, the newer text encoders read sentences
            if arch in (Arch.sd15, Arch.sdxl, Arch.illu, Arch.illu_v):
                text = f"{name}, {description}"
            else:
                text = f"{name} ({description})"
        else:
            text = name
        if ref := self.reference_layer(layer_names):
            text += f" <layer:{ref}>"
        if loras := self.loras.strip():
            text += f" {loras}"
        return text

    def always_text(self, layer_names: Iterable[str] | None = None):
        """What an entry for every prompt adds: its description (or name) and LoRAs."""
        parts = [" ".join(self.description.split()) or self.name.strip()]
        if ref := self.reference_layer(layer_names):
            parts.append(f"<layer:{ref}>")
        if loras := self.loras.strip():
            parts.append(loras)
        return " ".join(p for p in parts if p)

    def reference_layer(self, layer_names: Iterable[str] | None):
        ref = self.reference.strip()
        if not ref or (layer_names is not None and ref not in layer_names):
            return ""  # a removed reference layer is skipped, not an error
        return ref


def _find(characters: Iterable[Any], name: str):
    name = name.strip().lstrip("@").lower()
    return next((c for c in characters if c.name.strip().lower() == name), None)


class CharacterSheet(QObject):
    """All characters of the library, with the settings of one document."""

    added = pyqtSignal(Character)
    removed = pyqtSignal(Character)
    modified = pyqtSignal(QObject, str)

    def __init__(self, library: CharacterLibrary | None = None):
        super().__init__()
        self._library = CharacterLibrary() if library is None else library
        self._characters: list[Character] = []
        for shared in self._library:
            self._append(shared)
        self._library.added.connect(self._append)
        self._library.removed.connect(self._remove)

    def add(self, name: str = "", description: str = "", loras: str = ""):
        shared = self._library.add(name, description, loras)
        return next(c for c in self._characters if c.shared is shared)

    def remove(self, character: Character):
        """Removes the character from the library, and so from all documents."""
        self._library.remove(character.shared)

    def _append(self, shared: SharedCharacter):
        character = Character(shared)
        character.modified.connect(self._forward_modified)
        self._characters.append(character)
        self.added.emit(character)
        self.modified.emit(self, "characters")

    def _remove(self, shared: SharedCharacter):
        for character in [c for c in self._characters if c.shared is shared]:
            self._characters.remove(character)
            self.removed.emit(character)
            self.modified.emit(self, "characters")

    def find(self, name: str) -> Character | None:
        return _find(self._characters, name)

    def _find_copy(self, name: str, description: str, loras: str):
        """The character "name 2", "name 3".. if it was added for the same description before."""
        numbered = re.compile(rf"{re.escape(name)} \d+", re.IGNORECASE)
        for c in self._characters:
            if numbered.fullmatch(c.name) and (c.description, c.loras) == (description, loras):
                return c
        return None

    def _forward_modified(self, obj: QObject, name: str):
        self.modified.emit(obj, name)

    def serialize(self, prompts: Iterable[str]):
        """State to store in the document: its settings, and a copy of the characters it uses."""
        used = [c for c in self._characters if c.always]
        for prompt in prompts:
            used += self.mentions(prompt)
        result: list[dict[str, Any]] = []
        for character in self._characters:
            settings = serialize(character)
            if character in used:
                shared = serialize(character.shared)
                result.append({**shared, **settings, "shared": True})
            elif character.reference or not character.enabled:
                result.append({"name": character.name, **settings, "shared": True})
        return result

    def deserialize(self, state: Iterable[dict[str, Any]]):
        """Restores the settings of the document. Characters it uses which are not in the library
        are added: the document is from another computer, or from a version which stored the
        character sheet only in the document."""
        for entry in state:
            name = entry.get("name", "")
            description, loras = entry.get("description", ""), entry.get("loras", "")
            character = self.find(name) if name.strip() else None
            if not entry.get("shared", False):  # every document had its own characters
                if not (name.strip() or description or loras):
                    continue
                if character and (character.description, character.loras) != (description, loras):
                    character = self._find_copy(name.strip(), description, loras)
                    if character is None:
                        name = self._library.unique_name(name.strip(), 2)
                        log.info(f"Character {entry['name']} already exists, added as {name}")
            elif character is None and "description" not in entry:
                continue  # was removed from the library, and the document doesn't use it

            character = character or self.add(name, description, loras)
            deserialize(character, entry)

    def __iter__(self):
        return iter(self._characters)

    def __len__(self):
        return len(self._characters)

    def __getitem__(self, index: int):
        return self._characters[index]

    @property
    def active(self):
        return [c for c in self._characters if c.enabled and c.name.strip()]

    def mention_pattern(self):
        names = sorted({c.name.strip() for c in self.active}, key=len, reverse=True)
        if not names:
            return None
        alternatives = "|".join(re.escape(n) for n in names)
        return re.compile(rf"@({alternatives})(?![\w-])", re.IGNORECASE)

    def mentions(self, prompt: str):
        """Characters the prompt mentions with @Name, in order."""
        pattern = self.mention_pattern()
        if pattern is None:
            return []
        found = (self.find(m[1]) for m in pattern.finditer(prompt))
        return list(dict.fromkeys(c for c in found if c is not None))

    def expand(self, prompt: str, arch: Arch = Arch.auto, layer_names: Iterable[str] | None = None):
        """Replace every @Name in the prompt with the character's text."""
        pattern = self.mention_pattern()
        if pattern is None:
            return prompt
        layers = list(layer_names) if layer_names is not None else None

        def replace(m: re.Match[str]):
            character = self.find(m[1])
            return character.text(arch, layers) if character else m[0]

        return pattern.sub(replace, prompt)

    def apply(
        self,
        cond: ConditioningInput,
        arch: Arch = Arch.auto,
        layer_names: Iterable[str] | None = None,
    ):
        """Expand the mentions in the main prompt and the region prompts, and add the entries
        meant for every prompt. Changes `cond` in place and returns it."""
        if not self.active:
            return cond
        layers = list(layer_names) if layer_names is not None else None
        always = [c.always_text(layers) for c in self.active if c.always]
        always_text = ", ".join(t for t in always if t)

        def with_always(text: str):
            if not always_text:
                return text
            return f"{text}, {always_text}" if text.strip() else always_text

        cond.positive = with_always(self.expand(cond.positive, arch, layers))
        for region in cond.regions:
            region.positive = with_always(self.expand(region.positive, arch, layers))
            if region.caption:
                region.caption = self.expand(region.caption, arch, layers)
        return cond
