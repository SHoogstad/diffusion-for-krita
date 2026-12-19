from __future__ import annotations

from enum import Enum
from functools import partial

from .. import eventloop
from ..backend.client import Client
from ..document import LayerType
from ..image import Bounds
from ..localization import translate as _
from ..model import prompt_enhance, prompt_templates
from ..model.model import Error
from ..model.prompt_enhance import DescribeMode, improve_prompt
from ..model.prompt_history import menu_label, prompt_history
from ..model.properties import Binding, bind
from ..model.region import Region, RegionLink, RootRegion, translate_prompt
from ..model.root import root
from ..qt import sip
from ..qt.QtCore import QEvent, QMetaObject, QObject, QPoint, QRectF, QSize, Qt, QUrl, pyqtSignal
from ..qt.QtGui import (
    QColor,
    QDesktopServices,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QResizeEvent,
    QTextCursor,
)
from ..qt.QtWidgets import (
    QActionGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from ..settings import PromptEnhancer, Settings
from ..style import Arch
from ..util import ensure
from . import theme
from .control import ControlListWidget
from .settings import settings
from .widget import TextPromptWidget

# Region layers planned by Improve Prompt, opaque so the masks are solid
_box_colors = [0xFF5B8DEF, 0xFFEF8B5B, 0xFF6BC77A, 0xFFC76BC0, 0xFFE3C94F, 0xFF4FC9C9]


class InactiveRegionWidget(QFrame):
    activated = pyqtSignal(Region)

    region: RootRegion | Region

    _text: str

    def __init__(self, region: RootRegion | Region, parent: QWidget):
        super().__init__(parent)
        self.region = region
        self._text = self.region.positive.replace("\n", " ")

        self.setObjectName("InactiveRegionWidget")
        self.setFrameStyle(QFrame.Shape.StyledPanel)
        thumbnail = RegionThumbnailWidget(region, self)
        self._prompt = QLabel(self)
        layout = QHBoxLayout()
        if theme.legacy:
            self.setStyleSheet(f"QFrame#InactiveRegionWidget {{ background-color: {theme.base} }}")
            self._prompt.setCursor(Qt.CursorShape.IBeamCursor)
            layout.setContentsMargins(0, 0, 5, 0)
        else:
            self.setStyleSheet(
                f"QFrame#InactiveRegionWidget {{ background-color: {theme.base};"
                f" border: 1px solid {theme.line_base}; border-radius: {theme.radius}px; }}"
                f"QFrame#InactiveRegionWidget:hover {{ border-color: {theme.accent_cool}; }}"
            )
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setAttribute(Qt.WidgetAttribute.WA_Hover)
            layout.setContentsMargins(4, 3, 6, 3)
            layout.setSpacing(8)
        layout.addWidget(thumbnail, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self._prompt, 1)
        self.setLayout(layout)

        icon_size = int(1.2 * self.fontMetrics().height())
        for c in region.control:
            icon = theme.icon(f"control-{c.mode.name}")
            label = QLabel(self)
            label.setPixmap(icon.pixmap(icon_size, icon_size))
            layout.addWidget(label)

        if self._text == "":
            self._prompt.setStyleSheet(f"QLabel {{ font-style: italic; color: {theme.grey}; }}")
            if isinstance(region, Region):
                self._text = f"{region.name} - click to add regional text"
            else:
                self._text = _("Common text prompt - click to add content")

    def mousePressEvent(self, a0: QMouseEvent | None) -> None:
        self.activated.emit(self.region)
        return super().mousePressEvent(a0)

    def resizeEvent(self, a0: QResizeEvent | None) -> None:
        theme.set_text_clipped(self._prompt, self._text)
        return super().resizeEvent(a0)


class PromptHeader(Enum):
    none = 0
    icon = 1
    full = 2


class ActiveRegionWidget(QFrame):
    @staticmethod
    def _style(border: str):  # read when used: the look can change while Krita runs
        radius = "" if theme.legacy else f" border-radius: {theme.radius}px;"
        return (
            f"QFrame#ActiveRegionWidget {{ background-color: {theme.base};"
            f" border: 1px solid {border};{radius} }}"
        )

    @property
    def _style_base(self):
        return self._style(theme.line_base)

    @property
    def _style_focus(self):
        return self._style(theme.active if theme.legacy else theme.accent_cool)

    focused = pyqtSignal()

    def __init__(self, root: RootRegion, parent: QWidget, header=PromptHeader.full):
        super().__init__(parent)
        self._root = root
        self._region: RootRegion | Region | None = root
        self._bindings: list[QMetaObject.Connection | Binding] = []
        self._header_style = header
        self._translation_enabled = True
        self._is_slim = False

        self.setObjectName("ActiveRegionWidget")
        self.setFrameStyle(QFrame.Shape.StyledPanel)
        self.setStyleSheet(self._style_base)

        self._header_icon = RegionThumbnailWidget(self._region, self)
        self._header_label = QLabel(self)
        self._header_label.setStyleSheet(f"font-style: italic; color: {theme.grey};")

        self._link_button = QToolButton(self)
        self._link_button.setIcon(theme.icon("link"))
        self._link_button.setAutoRaise(True)

        self._remove_button = QToolButton(self)
        self._remove_button.setIcon(theme.icon("remove"))
        self._remove_button.setAutoRaise(True)
        self._remove_button.setToolTip(_("Remove this region"))

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 2, 0)
        header_layout.setSpacing(0)
        header_layout.addWidget(self._header_icon)
        header_layout.addSpacing(5)
        header_layout.addWidget(self._header_label, 1)
        header_layout.addWidget(self._link_button)
        header_layout.addWidget(self._remove_button)

        self._header = QWidget(self)
        self._header.setLayout(header_layout)

        self.positive = TextPromptWidget(parent=self)
        self.positive.handle_dragged.connect(self._handle_dragging)
        self.positive.installEventFilter(self)

        self.negative = TextPromptWidget(line_count=1, is_negative=True, parent=self)
        self.negative.handle_dragged.connect(self._handle_dragging)
        self.negative.installEventFilter(self)

        self._no_region = QWidget(self)
        self._no_region.setVisible(False)

        self._no_region_label = QLabel(_("Active layer is not linked to a region"), self._no_region)
        self._no_region_label.setStyleSheet(f"font-style: italic; color: {theme.grey};")

        self._new_region_button = QToolButton(self._no_region)
        self._new_region_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._new_region_button.setIcon(theme.icon("region-add"))
        self._new_region_button.setText(_("New region"))

        self._link_region_button = QToolButton(self._no_region)
        self._link_region_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._link_region_button.setIcon(theme.icon("link"))
        self._link_region_button.setText(_("Link region"))
        self._link_region_button.clicked.connect(self._show_link_menu)

        no_region_layout = QHBoxLayout()
        no_region_layout.setContentsMargins(4, 1, 4, 1)
        no_region_layout.addWidget(self._no_region_label, 1)
        no_region_layout.addWidget(self._new_region_button)
        no_region_layout.addWidget(self._link_region_button)
        self._no_region.setLayout(no_region_layout)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        if header is PromptHeader.icon:
            self._header.setVisible(False)
            positive_layout = QHBoxLayout()
            positive_layout.addWidget(self._header_icon, alignment=Qt.AlignmentFlag.AlignTop)
            positive_layout.addWidget(self.positive, 1)
            layout.addLayout(positive_layout)
        else:
            layout.addWidget(self._header)
            layout.addWidget(self.positive)
        layout.addWidget(self.negative)
        layout.addWidget(self._no_region)
        self.setLayout(layout)

        font_size = self.font().pointSize()
        self._language_button = QToolButton(self)
        self._language_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._language_button.setText(settings.prompt_translation.upper())
        self._language_button.setStyleSheet(
            f"QToolButton {{ font-size: {max(6, font_size - 2)}pt; background: #40808080;"
            " border: 1px solid #60808080; border-radius: 2px; }"
        )
        self._language_button.clicked.connect(self._toggle_translation_enabled)

        self._improve_button = QToolButton(self)
        self._improve_button.setIcon(theme.icon("improve-prompt"))
        self._improve_button.setAutoRaise(True)
        self._improve_button.clicked.connect(self._improve_prompt)
        self._improve_menu = QMenu(self._improve_button)
        self._improve_menu.setToolTipsVisible(True)
        self._improve_menu.aboutToShow.connect(self._fill_improve_menu)
        self._improve_button.setMenu(self._improve_menu)
        self._improve_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self._update_improve_tooltip()
        self._is_improving = False

        self._history_button = QToolButton(self)
        self._history_button.setIcon(theme.icon("history"))
        self._history_button.setAutoRaise(True)
        self._history_button.setToolTip(_("Recent and favorite prompts"))
        self._history_menu = QMenu(self._history_button)
        self._history_menu.setToolTipsVisible(True)
        self._history_menu.aboutToShow.connect(self._fill_history_menu)
        self._history_button.setMenu(self._history_menu)
        self._history_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._history_button.setStyleSheet("QToolButton::menu-indicator { image: none; }")

        font_height = QFontMetrics(self.font()).height()
        self._negative_warning = QLabel(self)
        self._negative_warning.setPixmap(theme.icon("alert").pixmap(font_height, font_height))
        self._negative_warning.setToolTip(_("The selected Style does not use the negative prompt."))
        self._negative_warning.setVisible(False)

        self._setup_bindings(self._region)
        settings.changed.connect(self.update_settings)

    @property
    def root(self):
        return self._root

    @root.setter
    def root(self, root: RootRegion):
        self._root = root

    @property
    def region(self):
        return self._region

    @region.setter
    def region(self, region: RootRegion | Region | None):
        if region != self._region:
            self._region = region
            self._setup_bindings(region)

    def _setup_bindings(self, region: RootRegion | Region | None):
        Binding.disconnect_all(self._bindings)
        is_root_region = isinstance(region, RootRegion)
        if is_root_region:
            self._root = region
            self._bindings = [
                bind(region, "positive", self.positive, "text"),
                bind(region, "negative", self.negative, "text"),
            ]
            if self.is_slim:
                evt = region.negative_enabled_live_changed
            else:
                evt = region.negative_enabled_changed
            self._bindings.append(evt.connect(self._show_negative_warning))
            self._show_negative_warning()
        elif isinstance(region, Region):
            self._root = region.root
            self._bindings = [
                bind(region, "positive", self.positive, "text"),
                region.layer_ids_changed.connect(self._update_links),
                self._link_button.clicked.connect(region.toggle_active_link),
                self._remove_button.clicked.connect(region.remove),
            ]
        else:  # Active layer is not linked to a region
            self._bindings = [self._root.layers.active_changed.connect(self._update_actions)]
            self._update_actions()
        self._bindings += [
            self._root.active_layer_changed.connect(self._update_links),
            self._new_region_button.clicked.connect(self._root.create_region_layer),
            self._root._model.translation_enabled_changed.connect(self._update_language),
        ]
        self._update_header()
        self._update_links()
        self._update_language()
        self._update_prompt_widgets()
        self.positive.move_cursor_to_end()
        self._link_button.setVisible(not is_root_region)
        self._remove_button.setVisible(not is_root_region)
        self.positive.setVisible(region is not None)
        self._no_region.setVisible(region is None)

    def focus(self):
        if not (self.positive.has_focus or self.negative.has_focus):
            self.positive.has_focus = True

    @property
    def header_style(self):
        return self._header_style

    @header_style.setter
    def header_style(self, value: PromptHeader):
        if value is self._header_style:
            return
        self._header_style = value
        self._update_header()

    def _update_header(self):
        style = self._header_style
        self._header.setVisible(len(self._root) > 0 and style is PromptHeader.full)
        self._header_icon.setVisible(self.region is not None and style is not PromptHeader.none)

    def _update_links(self):
        if isinstance(self._region, RootRegion):
            self._header_label.setText(_("Text prompt common to all regions"))
            self._header_icon.set_region(self._region)
        elif isinstance(self._region, Region):
            theme.set_text_clipped(
                self._header_label, f"{self._region.name} - " + _("Regional text prompt")
            )
            active_layer = self._root.layers.active
            link_enabled = False
            if self._region.is_linked(active_layer, RegionLink.direct):
                icon = "link-active"
                desc = _("Active layer is linked to this region - click to unlink")
                link_enabled = True
            elif self._root.is_linked(active_layer, RegionLink.indirect):
                icon = "link"
                desc = _("Active layer is linked to this region via a group layer")
            elif active_layer.type not in [LayerType.paint, LayerType.group]:
                icon = "link-disabled"
                desc = _("Only paint layers and groups can be linked to regions")
            elif self._root.is_linked(active_layer, RegionLink.direct):
                icon = "link-disabled"
                desc = _("Active layer is already linked to another region")
            elif Region.link_target(active_layer) is not active_layer:
                icon = "link-disabled"
                desc = _("Active layer is part of a group - select the group layer to link it")
            else:
                icon = "link-off"
                desc = _("Active layer is not linked - click to link it to this region")
                link_enabled = True
            self._link_button.setIcon(theme.icon(icon))
            self._link_button.setEnabled(link_enabled)
            self._link_button.setToolTip(desc)
            self._header_icon.set_region(self._region)

    def _update_actions(self):
        active_layer = self._root.layers.active
        can_link = active_layer.type in [LayerType.paint, LayerType.group]
        self._new_region_button.setEnabled(can_link)
        self._link_region_button.setEnabled(can_link)
        if can_link:
            self._no_region_label.setText(_("Active layer is not linked to a region"))
        else:
            self._no_region_label.setText(_("Active layer cannot be linked to a region"))

    def _show_link_menu(self):
        active_layer = self._root.layers.active
        menu = QMenu()
        for region in self._root:
            if region is not self._region:
                name = region.positive.replace("\n", " ")
                if name == "":
                    name = _("<No text prompt>")
                if len(name) > 20:
                    name = name[:17] + "..."

                def link(r: Region):
                    r.link(active_layer)
                    self.region = r

                action = ensure(menu.addAction(name))
                action.triggered.connect(partial(link, region))

        pos = self._link_region_button.rect().bottomLeft()
        menu.exec(self._link_region_button.mapToGlobal(pos))

    @property
    def is_slim(self):
        return self._is_slim

    @is_slim.setter
    def is_slim(self, value: bool):
        if value == self._is_slim:
            return
        self._is_slim = value
        self._update_prompt_widgets()

    @property
    def has_negative(self):
        return settings.show_negative_prompt and isinstance(self._region, RootRegion)

    def update_settings(self, key: str, value):
        if key in {"prompt_line_count", "prompt_line_count_live"}:
            self._update_prompt_widgets()
        elif key == "show_negative_prompt":
            self.negative.text = ""
            self._update_prompt_widgets()
        elif key == "prompt_translation":
            self._update_language()
        elif key in {"prompt_enhancer", "prompt_enhancer_llm"}:
            self._update_improve_tooltip()

    async def _replace_with_translation(self, client: Client):
        region = self.region
        if region is None:
            return
        if positive := region.positive:
            translated = await client.translate(positive, settings.prompt_translation)
            if self.region is region and positive == region.positive:
                region.positive = translated
        if isinstance(region, RootRegion) and region.negative:
            negative = region.negative
            translated = await client.translate(negative, settings.prompt_translation)
            if self.region is region and negative == region.negative:
                region.negative = translated

    def _toggle_translation_enabled(self):
        model = self._root._model
        ctrl_down = QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier
        if model.translation_enabled and bool(ctrl_down) and self.region is not None:
            translate_prompt(self.region)
        model.translation_enabled = not model.translation_enabled

    _lang_help_enabled = _(
        "Prompt translation is active! Click to disable and switch to original input."
    )
    _lang_help_disabled = _(
        "Translation is disabled. Click to enable prompt translation from your language to English"
    )
    _lang_help_translate = _("Use Ctrl+Click to replace the text with a translation immediately.")

    def _update_language(self):
        self._language_button.setVisible(bool(settings.prompt_translation))
        if settings.prompt_translation:
            enabled = self._root._model.translation_enabled
            lang = settings.prompt_translation if enabled else "en"
            self._language_button.setText(lang.upper())
            if enabled:
                text = self._lang_help_enabled
                if (client := root.connection.client_if_connected) and client.features.translation:
                    text += "\n" + self._lang_help_translate
            else:
                text = self._lang_help_disabled
            self._language_button.setToolTip(text)

    _improve_help = _(
        "Improve Prompt: rewrite the prompt in more detail with a language model (Ctrl+Z to undo)."
    )

    def _update_improve_tooltip(self):
        if settings.prompt_enhancer is PromptEnhancer.openai:
            name = _("OpenAI-compatible server")
            if model := self._openai_model_name():
                name += f" ({model})"
        else:
            name = prompt_enhance.llm_name(settings.prompt_enhancer_llm) or _("Automatic")
        text = f"{self._improve_help}\n" + _("Language model") + f": {name}\n"
        text += _("Click the arrow to choose the language model.")
        self._improve_button.setToolTip(text)

    def _fill_improve_menu(self):
        menu = self._improve_menu
        menu.clear()
        model = self._root._model
        client = root.connection.client_if_connected
        is_openai = settings.prompt_enhancer is PromptEnhancer.openai
        chosen = "" if is_openai else settings.prompt_enhancer_llm

        menu.addSection(_("Language model"))
        group = QActionGroup(menu)
        auto = prompt_enhance.automatic_llm(model.active_style, client)
        text = _("Automatic") + (f" ({auto})" if auto else "")
        tip = _("The fastest suitable model for the style on the server")
        self._add_llm_action(group, text, tip, "", not is_openai and not chosen)
        choices = prompt_enhance.llm_choices(client)
        if chosen and chosen not in choices:
            choices.append(chosen)
        for file in choices:
            name = prompt_enhance.llm_name(file)
            self._add_llm_action(group, name, file, file, file == chosen)
        server = settings.prompt_enhancer_model.strip() or settings.prompt_enhancer_url.strip()
        text = _("OpenAI-compatible server") + (f" ({server})" if server else "")
        tip = _("LM Studio, Ollama, llama.cpp... set it up in Settings > Interface")
        self._add_llm_action(group, text, tip, "", is_openai, openai=True)
        if is_openai:
            self._add_server_models_menu(menu)
        if client is None and not is_openai:
            note = ensure(menu.addAction(_("Connect to a server to list its language models")))
            note.setEnabled(False)

        menu.addSection(_("Describe Image"))
        self._add_describe_actions(menu)

        menu.addSeparator()
        self._add_setting_action(_("Show canvas and reference pictures"), "prompt_enhancer_vision")
        self._add_setting_action(_("Think before writing (slower)"), "prompt_enhancer_thinking")
        self._add_setting_action(
            _("Unload the language model afterwards"), "prompt_enhancer_unload"
        )
        arch = model.arch
        if prompt_enhance.uses_layout(arch):
            self._add_setting_action(
                _("Add regions when the picture needs a layout"), "prompt_enhancer_layout"
            )
        if any(prompt_templates.has_official(arch, editing) for editing in (False, True)):
            text = _("Model maker's own instructions (thinks, ~2 min)")
            self._add_setting_action(text, "prompt_enhancer_official")

        if arch is not Arch.auto:
            templates = ensure(menu.addMenu(_("Edit instructions")))
            templates.setToolTipsVisible(True)
            modes = [False, True] if arch.supports_edit else [arch.is_edit]
            keys = dict.fromkeys(prompt_templates.key(arch, editing) for editing in modes)
            for key in keys:
                is_edit = key.endswith("-edit")
                label = _("Edits and pictures") if is_edit else _("Text to image")
                action = ensure(templates.addAction(f"{label} ({key}.txt)"))
                action.setToolTip(
                    _("Opens your copy of the instructions. Delete it to use the built-in ones.")
                )
                action.triggered.connect(partial(self._open_improve_template, arch, is_edit))
            folder = ensure(templates.addAction(_("Open folder")))
            folder.triggered.connect(self._open_improve_templates_folder)

    def _add_setting_action(self, text: str, name: str):
        action = ensure(self._improve_menu.addAction(text))
        action.setCheckable(True)
        action.setChecked(getattr(settings, name))
        action.setToolTip(getattr(Settings, f"_{name}").desc)
        action.toggled.connect(partial(self._set_improve_setting, name))

    def _add_llm_action(
        self, group: QActionGroup, text: str, tip: str, file: str, checked: bool, openai=False
    ):
        action = ensure(self._improve_menu.addAction(text))
        action.setCheckable(True)
        action.setChecked(checked)
        action.setToolTip(tip)
        group.addAction(action)
        action.triggered.connect(partial(self._set_improve_llm, file, openai))

    def _openai_model_name(self):
        if chosen := settings.prompt_enhancer_model.strip():
            return chosen
        models = prompt_enhance.cached_server_models()
        return _("Automatic") + (f": {models[0]}" if models else "")

    def _add_server_models_menu(self, menu: QMenu):
        sub = ensure(menu.addMenu(_("Server model") + f": {self._openai_model_name()}"))
        sub.setToolTipsVisible(True)
        sub.aboutToShow.connect(partial(self._fill_server_models_menu, sub))
        eventloop.run(self._refresh_server_models(sub))

    def _fill_server_models_menu(self, sub: QMenu):
        sub.clear()
        chosen = settings.prompt_enhancer_model.strip()
        models = prompt_enhance.cached_server_models()
        group = QActionGroup(sub)
        auto = _("Automatic") + (f" ({models[0]})" if models else "")
        entries = [(auto, "")] + [(m, m) for m in models or []]
        if chosen and chosen not in (models or []):
            entries.append((chosen, chosen))
        for text, name in entries:
            action = ensure(sub.addAction(text))
            action.setCheckable(True)
            action.setChecked(name == chosen)
            if not name:
                action.setToolTip(_("The model the server has loaded, or else the first one"))
            group.addAction(action)
            action.triggered.connect(partial(self._set_server_model, name))
        if models is None:
            note = ensure(sub.addAction(_("Asking the server for its models...")))
            note.setEnabled(False)
        elif not models:
            note = ensure(sub.addAction(_("The server lists no models")))
            note.setEnabled(False)

    async def _refresh_server_models(self, sub: QMenu):
        await prompt_enhance.server_models(refresh=True)
        if not sip.isdeleted(sub):
            sub.setTitle(_("Server model") + f": {self._openai_model_name()}")
            if sub.isVisible():
                self._fill_server_models_menu(sub)
        if not sip.isdeleted(self):
            self._update_improve_tooltip()

    def _set_server_model(self, name: str, *args):
        settings.prompt_enhancer_model = name
        settings.save()
        self._update_improve_tooltip()

    def _set_improve_llm(self, file: str, openai: bool, *args):
        settings.prompt_enhancer = PromptEnhancer.openai if openai else PromptEnhancer.comfy
        if not openai:
            settings.prompt_enhancer_llm = file
        settings.save()
        self._update_improve_tooltip()

    def _set_improve_setting(self, name: str, value: bool):
        setattr(settings, name, value)
        settings.save()

    def _open_improve_template(self, arch: Arch, editing: bool, *args):
        folder = prompt_enhance.templates_dir()
        folder.mkdir(parents=True, exist_ok=True)
        file = prompt_templates.user_file(arch, editing, folder)
        if not file.exists():
            vision = settings.prompt_enhancer_vision
            text, __ = prompt_templates.builtin(arch, editing, vision)
            file.write_text(text + "\n", encoding="utf-8")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(file)))

    def _open_improve_templates_folder(self, *args):
        folder = prompt_enhance.templates_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _improve_prompt(self):
        if self._is_improving or self.region is None:
            return
        eventloop.run(self._run_improve_prompt(self.region))

    def _add_describe_actions(self, menu: QMenu):
        tip = _("A language model which can see looks at the selection (or the whole canvas)")
        tip += " " + _("and writes what it sees into this prompt (Ctrl+Z to undo).")
        for mode, text in (
            (DescribeMode.prompt, _("Describe as prompt")),
            (DescribeMode.tags, _("Describe as tags")),
        ):
            action = ensure(menu.addAction(theme.icon("describe"), text))
            action.setToolTip(tip)
            action.triggered.connect(partial(self.describe, mode))

    def describe(self, mode: DescribeMode, *args):
        """Write a prompt or tags for the selection (or the canvas) into this prompt."""
        if self._is_improving or self.region is None:
            return
        eventloop.run(self._run_describe(self.region, mode))

    async def _run_describe(self, region: RootRegion | Region, mode: DescribeMode):
        model = self._root._model
        original = region.positive
        self._is_improving = True
        self._improve_button.setEnabled(False)
        self._improve_button.setToolTip(_("Describing the image..."))
        try:
            client = root.connection.client_if_connected
            image = model.describe_image()
            result = await prompt_enhance.describe_image(image, mode, model.active_style, client)
            self._set_result(region, original, result)
        except Exception as e:
            model.error = Error.from_string(_("Describe Image failed") + f": {e!s}")
        finally:
            self._is_improving = False
            if not sip.isdeleted(self):
                self._improve_button.setEnabled(True)
                self._update_improve_tooltip()

    def _set_result(self, region: RootRegion | Region, original: str, result: str):
        if sip.isdeleted(self):  # the page was rebuilt meanwhile (look switch)
            region.positive = result
        elif self.region is region and region.positive == original:
            self._replace_positive(result)
        else:
            region.positive = result

    def _fill_history_menu(self):
        menu = self._history_menu
        menu.clear()
        history = prompt_history()
        current = self.region.positive.strip() if self.region is not None else ""

        if current:
            if history.is_favorite(current):
                text, icon = _("Remove this prompt from favorites"), "favorite-active"
            else:
                text, icon = _("Add this prompt to favorites"), "favorite"
            star = ensure(menu.addAction(theme.icon(icon), text))
            star.triggered.connect(
                partial(history.set_favorite, current, not history.is_favorite(current))
            )

        def add_prompts(title: str, prompts: list[str], icon: str):
            if not prompts:
                return
            menu.addSection(title)
            for prompt in prompts:
                action = ensure(menu.addAction(theme.icon(icon), menu_label(prompt)))
                action.setToolTip(prompt[:1000])
                action.triggered.connect(partial(self._use_prompt, prompt))

        add_prompts(_("Favorites"), history.favorites, "favorite-active")
        recent = [p for p in history.recent if p not in history.favorites]
        add_prompts(_("Recent"), recent, "history")

        if not history.favorites and not recent:
            note = ensure(menu.addAction(_("Prompts you generate with show up here")))
            note.setEnabled(False)
        if history.favorites:
            remove = ensure(menu.addMenu(_("Remove a favorite")))
            for prompt in history.favorites:
                action = ensure(remove.addAction(menu_label(prompt)))
                action.triggered.connect(partial(history.set_favorite, prompt, False))
        if recent:
            clear = ensure(menu.addAction(_("Clear recent prompts")))
            clear.triggered.connect(history.clear_recent)

    def _use_prompt(self, prompt: str, *args):
        if self.region is not None:
            self._set_result(self.region, self.region.positive, prompt)

    async def _run_improve_prompt(self, region: RootRegion | Region):
        model = self._root._model
        original = region.positive
        self._is_improving = True
        self._improve_button.setEnabled(False)
        self._improve_button.setToolTip(_("Improving prompt..."))
        try:
            client = root.connection.client_if_connected
            context = None
            if prompt_enhance.uses_pictures(model.arch):
                vision = settings.prompt_enhancer_vision
                context = model.prompt_enhance_context(original, images=vision)
            extent = model.document.extent
            layout = []
            if prompt_enhance.uses_layout(model.arch):
                layout = model.prompt_layout_boxes()
            if layout:
                result = await self._improve_layout(region, layout, extent)
            elif self._can_plan_layout(region):
                result = await self._plan_layout(region, extent)
            else:
                result = await improve_prompt(
                    original, model.active_style, client, model.is_editing, extent, context
                )
            if not result:  # the language model only wrote the region prompts
                return
            self._set_result(region, original, result)
        except Exception as e:
            model.error = Error.from_string(_("Improve Prompt failed") + f": {e!s}")
        finally:
            self._is_improving = False
            if not sip.isdeleted(self):
                self._improve_button.setEnabled(True)
                self._update_improve_tooltip()

    async def _improve_layout(
        self, region: RootRegion | Region, layout: list[tuple[Region, Bounds]], extent
    ):
        """MOSS-Image: the regions are boxes of a layout. The root prompt improves the caption
        and every region prompt, a region prompt only its own box."""
        model = self._root._model
        client = root.connection.client_if_connected
        style = model.active_style
        boxes = [prompt_enhance.LayoutBox(r.positive, b) for r, b in layout]
        if isinstance(region, Region):
            index = next((i for i, (r, __) in enumerate(layout) if r is region), None)
            if index is None:  # the region has no box (eg. covers everything)
                return await improve_prompt(region.positive, style, client, False, extent)
            prompt = region.root.positive
            return await prompt_enhance.improve_box(prompt, boxes[index], style, client, extent)

        caption, descriptions = await prompt_enhance.improve_layout(
            region.positive, boxes, style, client, extent
        )
        for (r, __), text in zip(layout, descriptions):
            if text and not sip.isdeleted(r):
                r.positive = text
        return caption

    def _can_plan_layout(self, region: RootRegion | Region):
        """MOSS-Image without regions: the language model may add some."""
        model = self._root._model
        return (
            isinstance(region, RootRegion)
            and settings.prompt_enhancer_layout
            and prompt_enhance.uses_layout(model.arch)
            and not model.is_editing
            and len(model.active_regions) == 0
        )

    async def _plan_layout(self, region: RootRegion, extent):
        model = self._root._model
        client = root.connection.client_if_connected
        caption, boxes = await prompt_enhance.plan_layout(
            region.positive, model.active_style, client, extent
        )
        if boxes and not sip.isdeleted(region) and len(region) == 0:
            for i, box in enumerate(boxes):
                color = _box_colors[i % len(_box_colors)]
                region.create_box_region(box.prompt, box.bounds, color)
        return caption

    def insert_text(self, text: str):
        cursor = self.positive.textCursor()
        before = self.positive.text[: cursor.position()]
        if before and not before[-1].isspace():
            text = " " + text
        cursor.insertText(text + " ")
        self.positive.setTextCursor(cursor)
        self.positive.setFocus()

    def _replace_positive(self, text: str):
        """Replace the text as one edit, so that Ctrl+Z restores the original prompt."""
        with theme.SignalBlocker(self.positive):  # no auto-completion popup
            cursor = self.positive.textCursor()
            cursor.beginEditBlock()
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertText(text)
            cursor.endEditBlock()
        self.positive.text_changed.emit(self.positive.text)

    def _update_prompt_widgets(self):
        if not self.is_slim:
            self.positive.line_count = settings.prompt_line_count
        elif isinstance(self._region, Region):
            self.positive.line_count = 1
        elif self.has_negative:
            self.positive.line_count = max(1, settings.prompt_line_count_live - 1)
        else:
            self.positive.line_count = settings.prompt_line_count_live
        self.negative.setVisible(self.has_negative)
        self._layout_language_button()
        self._setup_resize_handle()
        self._show_negative_warning()

    def _layout_language_button(self):
        s = self.fontMetrics().height() + 4
        pos = self.positive.geometry().topRight()
        style = self._improve_button.style()
        arrow = style.pixelMetric(QStyle.PixelMetric.PM_MenuButtonIndicator) if style else 12
        width = s + arrow + 2
        self._improve_button.resize(QSize(width, s))
        self._improve_button.move(pos.x() - width - 2, pos.y() + 2)
        self._improve_button.raise_()
        self._history_button.resize(QSize(s, s))
        self._history_button.move(pos.x() - width - s - 3, pos.y() + 2)
        self._history_button.raise_()

        if settings.prompt_translation:
            pos = self.positive.geometry().bottomRight()
            if self.has_negative:
                pos = self.negative.geometry().bottomRight()
            s = QSize(self.fontMetrics().horizontalAdvance("EN"), self.fontMetrics().height())
            self._language_button.move(pos.x() - s.width() - 2, pos.y() - s.height() - 2)
            self._language_button.resize(s)

        if self.has_negative:
            pos = self.negative.geometry().bottomRight()
            if settings.prompt_translation:
                pos = pos - QPoint(self._language_button.width() + 4, 0)
            s = self.fontMetrics().height() + 2
            self._negative_warning.move(pos.x() - s - 2, pos.y() - s - 2)
            self._negative_warning.resize(QSize(s, s))

    def _show_negative_warning(self):
        if isinstance(self._region, RootRegion):
            r = self._region
            enabled = r.negative_enabled_live if self.is_slim else r.negative_enabled
            self._negative_warning.setVisible(settings.show_negative_prompt and not enabled)
        else:
            self._negative_warning.setVisible(False)

    def _setup_resize_handle(self):
        can_resize = not (isinstance(self._region, Region) and self.is_slim)
        self.positive.is_resizable = not self.has_negative and can_resize
        self.negative.is_resizable = self.has_negative and can_resize

    def _handle_dragging(self, y_pos: int):
        # math determined experimentally, sorry :(
        if self.has_negative:
            pos_height = self.positive.contentsRect().height()
            neg_height = self.negative.contentsRect().height()
            new_height = y_pos - neg_height + pos_height - 10
        else:
            new_height = y_pos - 5
        fm = QFontMetrics(ensure(self.positive.document()).defaultFont())
        new_line_count = round(new_height / fm.lineSpacing())
        if 1 <= new_line_count <= theme.prompt_max_line_count:
            if self.is_slim:
                settings.prompt_line_count_live = new_line_count
            else:
                settings.prompt_line_count = new_line_count
            self._update_prompt_widgets()

    def resizeEvent(self, a0):
        super().resizeEvent(a0)
        self._layout_language_button()

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:
        if a1 and a1.type() == QEvent.Type.FocusIn:
            self.setStyleSheet(self._style_focus)
            self.focused.emit()
        elif a1 and a1.type() == QEvent.Type.FocusOut:
            self.setStyleSheet(self._style_base)
        return False


class RegionPromptWidget(QWidget):
    activated = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._regions: RootRegion = root.null_model.regions
        self._inactive_regions: list[InactiveRegionWidget] = []
        self._bindings: list[QMetaObject.Connection] = []

        self._prompt = ActiveRegionWidget(self._regions, self)
        self._prompt.positive.activated.connect(self.activated)
        self._prompt.negative.activated.connect(self.activated)

        self._control = ControlListWidget(self._regions.active_or_root.control, parent=self)
        self._regions_above = QVBoxLayout()
        self._regions_below = QVBoxLayout()

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(self._regions_above)
        layout.addWidget(self._prompt)
        layout.addLayout(self._regions_below)
        layout.addSpacing(4)
        layout.addWidget(self._control)
        self.setLayout(layout)

        self._update_active()

    @property
    def regions(self):
        return self._regions

    @regions.setter
    def regions(self, regions: RootRegion):
        if regions == self._regions:
            return
        self._regions = regions
        self._setup_bindings()

    def _setup_bindings(self):
        Binding.disconnect_all(self._bindings)
        regions = self._regions
        self._bindings = [
            regions.active_changed.connect(self._setup_region_bindings),
            regions.added.connect(self._show_inactive_regions),
            regions.removed.connect(self._show_inactive_regions),
        ]
        self._update_active()

    def _update_active(self):
        self._setup_region_bindings(self._regions.active_or_root)

    def _setup_region_bindings(self, region: RootRegion | Region | None):
        region = region or self._regions
        self._prompt.region = region
        self._control.model = region.control
        self._show_inactive_regions()

    def _add_inactive_region(self, region: RootRegion | Region, layout: QVBoxLayout):
        widget = InactiveRegionWidget(region, self)
        widget.activated.connect(self._activate_region)
        self._inactive_regions.append(widget)
        layout.addWidget(widget)

    def _show_inactive_regions(self):
        active = self._regions.active_or_root

        for widget in self._inactive_regions:
            widget.deleteLater()
        self._inactive_regions.clear()

        below, above = active.siblings  # sorted from bottom to top
        for region in (r for r in self._regions if r != active and not r.has_links):
            self._add_inactive_region(region, self._regions_above)
        for region in reversed(above):
            self._add_inactive_region(region, self._regions_above)
        for region in reversed(below):
            self._add_inactive_region(region, self._regions_below)
        if not isinstance(active, RootRegion):
            self._add_inactive_region(self._regions, self._regions_below)

    def _activate_region(self, region: RootRegion | Region):
        self._regions.active = region
        self._prompt.focus()

    def describe(self, mode: DescribeMode):
        self._prompt.describe(mode)

    def insert_text(self, text: str):
        """Insert text at the cursor of the active prompt, eg. a character's @Name."""
        self._prompt.insert_text(text)


class RegionThumbnailWidget(QLabel):
    def __init__(self, region: RootRegion | Region, parent: QWidget):
        super().__init__(parent)
        self.set_region(region)

    def set_region(self, region: RootRegion | Region):
        font_height = self.fontMetrics().height()
        icon_size = int(1.5 * font_height + 6)
        if isinstance(region, Region):
            if layer := region.first_layer:
                parent_bounds = layer.parent_layer.bounds if layer.parent_layer else layer.bounds
                parent_bounds = Bounds.at_least(parent_bounds, icon_size)
                layer_bounds = layer.bounds.relative_to(parent_bounds)
                scale = icon_size / parent_bounds.height
                canvas_extent = parent_bounds.extent * scale
                thumb_bounds = Bounds.scale(layer_bounds, scale)
                thumb_bounds = Bounds.minimum_size(thumb_bounds, 4, canvas_extent)
                thumb_bounds = thumb_bounds or Bounds(0, 0, *canvas_extent)
                thumb = layer.thumbnail(thumb_bounds.extent)
                image = QImage(*canvas_extent, QImage.Format.Format_ARGB32)
                painter = QPainter(image)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
                painter.fillRect(image.rect(), Qt.GlobalColor.transparent)
                painter.drawImage(*thumb_bounds.offset, thumb)
                painter.end()
                icon_image = QPixmap.fromImage(image)
            else:
                icon_image = theme.icon("region-prompt")
            self.setToolTip(_("Text prompt for region") + f" {region.name}")
        else:
            icon_image = theme.icon("root")
            self.setToolTip(_("Text which is common to all regions"))
        if isinstance(icon_image, QIcon):
            size = int(1.2 * font_height)
            offset = (icon_size - size) // 2
            image = QImage(icon_size, icon_size, QImage.Format.Format_ARGB32)
            painter = QPainter(image)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.fillRect(image.rect(), Qt.GlobalColor.transparent)
            painter.drawPixmap(offset, offset, icon_image.pixmap(size, size))
            painter.end()
            icon_image = QPixmap.fromImage(image)
        elif not theme.legacy:
            icon_image = self._rounded(icon_image)
        self.setPixmap(icon_image)

    @staticmethod
    def _rounded(pixmap: QPixmap):
        result = QPixmap(pixmap.size())
        result.fill(Qt.GlobalColor.transparent)
        painter = QPainter(result)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(result.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 4, 4)
        painter.setClipPath(clip)
        painter.fillRect(result.rect(), QColor(theme.line))
        painter.drawPixmap(0, 0, pixmap)
        painter.setClipping(False)
        painter.setPen(QPen(QColor(theme.grey), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 4, 4)
        painter.end()
        return result
