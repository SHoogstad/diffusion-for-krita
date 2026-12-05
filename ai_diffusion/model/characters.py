"""Character sheet: characters and styles which a document uses again and again.

Each entry has a name, a description, optional LoRAs and an optional reference layer. Writing
`@Name` in a prompt (the main prompt, a region prompt or an inpaint prompt) puts the entry in:
the name and its description, the LoRAs, and the reference layer as a reference picture
(`<layer:name>`, which edit models get as a numbered picture and other models as a reference
control). Entries marked "every prompt" are added to all prompts without being mentioned, eg. a
style or a setting.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..backend.api import ConditioningInput
from ..backend.resources import Arch
from ..qt.QtCore import QObject, pyqtSignal
from .properties import ObservableProperties, Property


class Character(QObject, ObservableProperties):
    name = Property("", persist=True)
    description = Property("", persist=True)
    loras = Property("", persist=True)  # eg. "<lora:gina_v2:0.8>"
    reference = Property("", persist=True)  # name of a layer with a picture of the character
    always = Property(False, persist=True)  # added to every prompt
    enabled = Property(True, persist=True)

    name_changed = pyqtSignal(str)
    description_changed = pyqtSignal(str)
    loras_changed = pyqtSignal(str)
    reference_changed = pyqtSignal(str)
    always_changed = pyqtSignal(bool)
    enabled_changed = pyqtSignal(bool)
    modified = pyqtSignal(QObject, str)

    def __init__(self, name: str = "", description: str = ""):
        super().__init__()
        self.name = name
        self.description = description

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


class CharacterSheet(QObject):
    added = pyqtSignal(Character)
    removed = pyqtSignal(Character)
    modified = pyqtSignal(QObject, str)

    def __init__(self):
        super().__init__()
        self._characters: list[Character] = []

    def add(self, name: str = "", description: str = ""):
        character = Character(name or self.unique_name(), description)
        return self._append(character)

    def emplace(self):
        """An empty entry, filled in when a document is loaded."""
        return self._append(Character())

    def _append(self, character: Character):
        character.modified.connect(self._forward_modified)
        self._characters.append(character)
        self.added.emit(character)
        self.modified.emit(self, "characters")
        return character

    def remove(self, character: Character):
        if character in self._characters:
            self._characters.remove(character)
            self.removed.emit(character)
            self.modified.emit(self, "characters")

    def find(self, name: str):
        name = name.strip().lstrip("@").lower()
        return next((c for c in self._characters if c.name.strip().lower() == name), None)

    def unique_name(self, base="Character"):
        names = {c.name.strip().lower() for c in self._characters}
        index = 1
        while f"{base} {index}".lower() in names:
            index += 1
        return f"{base} {index}"

    def _forward_modified(self, obj: QObject, name: str):
        self.modified.emit(obj, name)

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
