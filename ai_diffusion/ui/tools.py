"""The Tools menu of the Generation workspace: Describe Image, Remove Background, the character
sheet and comic pages."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from ..image import Bounds
from ..localization import translate as _
from ..model import comic
from ..model.characters import Character, CharacterSheet
from ..model.model import DocumentModel, Error, ErrorKind
from ..model.prompt_enhance import DescribeMode
from ..model.root import root
from ..qt.QtCore import QSize, Qt
from ..qt.QtWidgets import (
    QActionGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from ..settings import settings
from ..util import ensure
from . import theme
from .widget import TextPromptWidget

if TYPE_CHECKING:
    from .region import RegionPromptWidget


class ToolsButton(QToolButton):
    """Button with the tools menu, next to Add Control Layer and Add Region."""

    def __init__(self, prompt: RegionPromptWidget, parent: QWidget | None = None):
        super().__init__(parent)
        self._prompt = prompt
        self.model: DocumentModel | None = None
        self.setIcon(theme.icon("tools"))
        self.setToolTip(_("Tools: describe the image, remove backgrounds, characters, comics"))
        self.setAutoRaise(True)
        icon_height = self.iconSize().height()
        self.setIconSize(QSize(int(icon_height * 1.25), icon_height))
        self._menu = QMenu(self)
        self._menu.setToolTipsVisible(True)
        self._menu.aboutToShow.connect(self._fill_menu)
        self.setMenu(self._menu)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setStyleSheet("QToolButton::menu-indicator { image: none; }")

    def _action(self, menu: QMenu, icon: str, text: str, tip: str, slot):
        action = ensure(menu.addAction(theme.icon(icon), text))
        action.setToolTip(tip)
        action.triggered.connect(slot)
        return action

    def _fill_menu(self):
        menu = self._menu
        menu.clear()
        describe_tip = _("A language model which can see describes the selection (or the canvas)")
        describe_tip += " " + _("and writes it into the active prompt.")
        menu.addSection(_("Image"))
        self._action(
            menu,
            "describe",
            _("Describe as prompt"),
            describe_tip,
            partial(self._prompt.describe, DescribeMode.prompt),
        )
        self._action(
            menu,
            "describe",
            _("Describe as tags"),
            describe_tip,
            partial(self._prompt.describe, DescribeMode.tags),
        )
        self._action(
            menu,
            "remove-background",
            _("Remove background"),
            _("Cut out the subject of the active layer with a transparency mask (BiRefNet).")
            + " "
            + _("With a selection only the selected part is kept."),
            self._remove_background,
        )
        self._add_background_models(menu)

        menu.addSection(_("Characters"))
        self._action(
            menu,
            "character",
            _("Character sheet..."),
            _("Characters and styles you use again: write @Name in a prompt to use one."),
            self._show_character_sheet,
        )
        if self.model and len(self.model.characters) > 0:
            insert = ensure(menu.addMenu(theme.icon("character"), _("Insert character")))
            for character in self.model.characters:
                if character.name.strip():
                    action = ensure(insert.addAction(character.tag))
                    action.triggered.connect(partial(self._prompt.insert_text, character.tag))

        menu.addSection(_("Comic"))
        self._action(
            menu,
            "comic",
            _("Comic panels..."),
            _("Split the page into panels: every panel is a region with its own prompt."),
            self._show_comic_dialog,
        )
        self._action(
            menu,
            "generate-region",
            _("Generate panels one by one"),
            _("Queue one generation for each panel."),
            self._generate_panels,
        )
        bubbles = ensure(menu.addMenu(theme.icon("speech-bubble"), _("Add text")))
        for kind, text in (
            (comic.BubbleKind.speech, _("Speech bubble...")),
            (comic.BubbleKind.thought, _("Thought bubble...")),
            (comic.BubbleKind.shout, _("Shout bubble...")),
            (comic.BubbleKind.caption, _("Caption box...")),
        ):
            action = ensure(bubbles.addAction(text))
            action.setToolTip(_("Goes into the selection, or the top of the active panel."))
            action.triggered.connect(partial(self._add_bubble, kind))

    def _report(self, e: Exception):
        if self.model:
            self.model.error = Error(ErrorKind.plugin_error, str(e))

    def _add_background_models(self, menu: QMenu):
        client = root.connection.client_if_connected
        files = client.models.background_removal if client else []
        if len(files) < 2 or client is None:
            return
        current = client.models.background_removal_model(settings.background_removal_model)
        sub = ensure(menu.addMenu(theme.icon("remove-background"), _("Background removal model")))
        sub.setToolTipsVisible(True)
        group = QActionGroup(sub)
        for file in files:
            action = ensure(sub.addAction(client.models.background_removal_label(file)))
            action.setToolTip(file)
            action.setCheckable(True)
            action.setChecked(file == current)
            action.triggered.connect(partial(self._set_background_model, file))
            group.addAction(action)

    def _set_background_model(self, file: str):
        settings.background_removal_model = file
        settings.save()

    def _remove_background(self):
        if self.model:
            self.model.remove_background()

    def _show_character_sheet(self):
        if self.model:
            dialog = CharacterSheetDialog(self.model, self._prompt, self.window())
            dialog.exec()

    def _show_comic_dialog(self):
        if self.model:
            dialog = ComicPanelsDialog(self.model, self.window())
            dialog.exec()

    def _generate_panels(self):
        if self.model:
            try:
                comic.generate_panels(self.model)
            except Exception as e:
                self._report(e)

    def _add_bubble(self, kind: comic.BubbleKind):
        if not self.model:
            return
        title = _("Add text")
        label = _("Text for the bubble:")
        text, ok = QInputDialog.getMultiLineText(self.window(), title, label)
        if not ok or not text.strip():
            return
        try:
            bounds: Bounds | None = self.model.document.selection_bounds
            comic.add_bubble(self.model, text, kind, bounds)
        except Exception as e:
            self._report(e)


class CharacterSheetDialog(QDialog):
    def __init__(self, model: DocumentModel, prompt: RegionPromptWidget, parent=None):
        super().__init__(parent)
        self._model = model
        self._prompt = prompt
        self._sheet: CharacterSheet = model.characters
        self._current: Character | None = None
        self.setWindowTitle(_("Character Sheet"))
        self.setMinimumSize(720, 500)
        if theme.docker_stylesheet:
            self.setStyleSheet(theme.docker_stylesheet)

        help = QLabel(
            _(
                "Write @Name in a prompt (main prompt, region or inpaint) to put a character in:"
                " its description, its LoRAs and its reference picture."
            )
            + " "
            + _("Characters are shared by all your documents."),
            self,
        )
        help.setWordWrap(True)
        help.setStyleSheet(f"color: {theme.grey};")

        self._list = QListWidget(self)
        self._list.currentRowChanged.connect(self._select)
        add_button = QPushButton(theme.icon("add"), _("Add"), self)
        add_button.clicked.connect(self._add)
        remove_button = QPushButton(theme.icon("remove"), _("Remove"), self)
        remove_button.setToolTip(_("Remove the character from all documents"))
        remove_button.clicked.connect(self._remove)
        list_buttons = QHBoxLayout()
        list_buttons.addWidget(add_button)
        list_buttons.addWidget(remove_button)
        list_layout = QVBoxLayout()
        list_layout.addWidget(self._list, 1)
        list_layout.addLayout(list_buttons)

        self._name = QLineEdit(self)
        self._name.setPlaceholderText(_("eg. Gina"))
        self._name.textEdited.connect(partial(self._set, "name"))
        self._description = QPlainTextEdit(self)
        self._description.setPlaceholderText(
            _("eg. tall woman with a red ponytail, green tracksuit, freckles")
        )
        self._description.textChanged.connect(self._description_changed)
        self._loras = QLineEdit(self)
        self._loras.setPlaceholderText("<lora:name:0.8>")
        self._loras.setToolTip(
            _("Use <lora:name:0.8:start=3:stop=5> to use the LoRA only for sampling steps 3 to 5.")
        )
        self._loras.textEdited.connect(partial(self._set, "loras"))
        self._reference = QComboBox(self)
        self._reference.setEditable(False)
        self._reference.activated.connect(self._reference_changed)
        use_active = QToolButton(self)
        use_active.setText(_("Use active layer"))
        use_active.clicked.connect(self._use_active_layer)
        reference_layout = QHBoxLayout()
        reference_layout.addWidget(self._reference, 1)
        reference_layout.addWidget(use_active)
        document_label = QLabel(_("In this document:"), self)
        document_label.setStyleSheet(f"color: {theme.grey};")
        self._always = QCheckBox(_("Add to every prompt (eg. a style or setting)"), self)
        self._always.toggled.connect(partial(self._set, "always"))
        self._enabled = QCheckBox(_("Enabled"), self)
        self._enabled.toggled.connect(partial(self._set, "enabled"))
        self._insert = QPushButton(_("Insert into prompt"), self)
        self._insert.clicked.connect(self._insert_tag)

        form = QFormLayout()
        form.addRow(_("Name"), self._name)
        form.addRow(_("Description"), self._description)
        form.addRow(_("LoRAs"), self._loras)
        form.addRow("", document_label)
        form.addRow(_("Reference layer"), reference_layout)
        form.addRow("", self._always)
        form.addRow("", self._enabled)
        form.addRow("", self._insert)
        self._form = QWidget(self)
        self._form.setLayout(form)

        columns = QHBoxLayout()
        columns.addLayout(list_layout, 1)
        columns.addWidget(self._form, 2)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(help)
        layout.addLayout(columns, 1)
        layout.addWidget(buttons)

        self._refresh_list()

    def _refresh_list(self, select: int = 0):
        self._list.clear()
        for character in self._sheet:
            self._list.addItem(QListWidgetItem(self._label(character)))
        if len(self._sheet) > 0:
            self._list.setCurrentRow(min(select, len(self._sheet) - 1))
        else:
            self._select(-1)

    def _label(self, character: Character):
        label = character.tag if character.name.strip() else _("(no name)")
        if not character.enabled:
            label += " " + _("(off)")
        return label

    def _select(self, row: int):
        self._current = self._sheet[row] if 0 <= row < len(self._sheet) else None
        c = self._current
        self._form.setEnabled(c is not None)
        with theme.SignalBlocker(self._name), theme.SignalBlocker(self._description):
            self._name.setText(c.name if c else "")
            self._description.setPlainText(c.description if c else "")
        with theme.SignalBlocker(self._loras), theme.SignalBlocker(self._always):
            self._loras.setText(c.loras if c else "")
            self._always.setChecked(c.always if c else False)
        with theme.SignalBlocker(self._enabled):
            self._enabled.setChecked(c.enabled if c else True)
        self._fill_references()

    def _fill_references(self):
        c = self._current
        with theme.SignalBlocker(self._reference):
            self._reference.clear()
            self._reference.addItem(_("None"), "")
            names = [l.name for l in self._model.layers.images]
            for name in dict.fromkeys(names):
                self._reference.addItem(name, name)
            if c and c.reference and c.reference not in names:
                self._reference.addItem(c.reference + " " + _("(missing)"), c.reference)
            index = self._reference.findData(c.reference if c else "")
            self._reference.setCurrentIndex(max(0, index))

    def _set(self, name: str, value):
        if self._current is None:
            return
        setattr(self._current, name, value)
        if name in ("name", "enabled"):
            if item := self._list.currentItem():
                item.setText(self._label(self._current))

    def _description_changed(self):
        self._set("description", self._description.toPlainText())

    def _reference_changed(self, index: int):
        self._set("reference", self._reference.itemData(index) or "")

    def _use_active_layer(self):
        layer = self._model.layers.active
        if self._current is not None and not layer.is_root:
            self._current.reference = layer.name
            self._fill_references()

    def _add(self):
        self._sheet.add()
        self._refresh_list(len(self._sheet) - 1)
        self._name.setFocus()
        self._name.selectAll()

    def _remove(self):
        if self._current is not None:
            row = self._list.currentRow()
            self._sheet.remove(self._current)
            self._refresh_list(max(0, row - 1))

    def _insert_tag(self):
        if self._current is not None and self._current.name.strip():
            self._prompt.insert_text(self._current.tag)


class ComicPanelsDialog(QDialog):
    def __init__(self, model: DocumentModel, parent=None):
        super().__init__(parent)
        self._model = model
        self.setWindowTitle(_("Comic Panels"))
        self.setMinimumWidth(480)
        if theme.docker_stylesheet:
            self.setStyleSheet(theme.docker_stylesheet)

        extent = model.document.extent
        short = min(extent.width, extent.height)

        self._layout = QComboBox(self)
        for layout in comic.layouts:
            self._layout.addItem(layout.name, ",".join(str(n) for n in layout.rows))
        self._layout.addItem(_("Custom"), "")
        self._layout.setCurrentIndex(6)  # manga page
        self._layout.currentIndexChanged.connect(self._layout_changed)
        self._rows = QLineEdit(self)
        self._rows.setPlaceholderText(_("Panels per row, top to bottom, eg. 2, 1, 2"))
        self._rows.textEdited.connect(self._update_count)

        def spin(value: int, maximum: int):
            box = QSpinBox(self)
            box.setRange(0, maximum)
            box.setValue(value)
            box.setSuffix(" px")
            return box

        self._margin = spin(max(8, round(short * 0.04)), short // 4)
        self._gutter = spin(max(6, round(short * 0.02)), short // 4)
        self._border = spin(max(2, round(short * 0.004)), 64)

        self._page_prompt = QLineEdit(self)
        self._page_prompt.setPlaceholderText(
            _("eg. comic page, black and white manga, screentones")
        )
        self._page_prompt.setText(model.regions.positive)
        self._panel_prompts = TextPromptWidget(line_count=8, parent=self)
        self._panel_prompts.setFrameStyle(QFrame.Shape.StyledPanel)
        self._panel_prompts.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._panel_prompts.setPlaceholderText(
            _("One line per panel, eg.\n@Gina enters the gym\nclose-up of @Gina, surprised")
        )
        self._count = QLabel(self)
        self._count.setStyleSheet(f"color: {theme.grey};")

        form = QFormLayout()
        form.addRow(_("Layout"), self._layout)
        form.addRow(_("Rows"), self._rows)
        form.addRow(_("Page margin"), self._margin)
        form.addRow(_("Gap between panels"), self._gutter)
        form.addRow(_("Border width"), self._border)
        form.addRow(_("Page prompt"), self._page_prompt)
        form.addRow(_("Panel prompts"), self._panel_prompts)
        form.addRow("", self._count)

        note = QLabel(
            _(
                "Every panel becomes a region with its own prompt. Generate draws the whole page"
                " at once; Tools > Generate panels one by one draws each panel on its own."
            ),
            self,
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {theme.grey};")

        buttons = QDialogButtonBox(self)
        create = ensure(
            buttons.addButton(_("Create panels"), QDialogButtonBox.ButtonRole.AcceptRole)
        )
        create.setIcon(theme.icon("comic"))
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._create)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self._layout_changed()

    def _layout_changed(self, *args):
        rows = self._layout.currentData()
        if rows:
            self._rows.setText(rows.replace(",", ", "))
        self._rows.setEnabled(not rows)
        self._update_count()

    def _update_count(self, *args):
        try:
            rows = comic.parse_rows(self._rows.text())
            self._count.setText(_("Panels") + f": {sum(rows)}")
        except ValueError as e:
            self._count.setText(str(e))

    def _create(self):
        try:
            rows = comic.parse_rows(self._rows.text())
            prompts = self._panel_prompts.toPlainText().splitlines()
            comic.create_page(
                self._model,
                rows,
                self._margin.value(),
                self._gutter.value(),
                self._border.value(),
                self._page_prompt.text(),
                prompts,
            )
            self.accept()
        except Exception as e:
            self._count.setText(str(e))
            self._count.setStyleSheet(f"color: {theme.red};")
