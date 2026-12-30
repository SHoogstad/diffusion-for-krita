"""The Tools menu, the prompt history menu and the character / comic dialogs build and work.
Widgets need a QApplication, which the test process doesn't have, so this runs in a subprocess."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

root_dir = Path(__file__).parent.parent

script = r"""
import asyncio, sys, tempfile, traceback
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from ai_diffusion.qt.QtWidgets import QApplication
from ai_diffusion.qt.QtCore import QEvent
app = QApplication([])
errors = []
sys.excepthook = lambda *a: (errors.append(a), traceback.print_exception(*a))
from ai_diffusion import eventloop
eventloop.setup()
from ai_diffusion.model.root import root
root.init()
from krita import Krita
from ai_diffusion.document import KritaDocument
from ai_diffusion.model import comic, prompt_history as ph
from ai_diffusion.model.characters import CharacterLibrary
from ai_diffusion.model.connection import Connection, ConnectionState
from ai_diffusion.model.custom_workflow import WorkflowCollection
from ai_diffusion.model.model import DocumentModel
from ai_diffusion.ui.diffusion import DiffusionPanel, WelcomeWidget
from ai_diffusion.ui.tools import CharacterSheetDialog, ComicPanelsDialog
from tests.mock.client import MockClient

CharacterLibrary._instance = CharacterLibrary()  # in memory

def pump():
    for _ in range(30):
        app.processEvents()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

async def stage():
    doc = Krita.instance().openDocument("test")
    Krita.instance().setActiveDocument(doc)
    conn = Connection()
    conn.connect(MockClient())
    for _ in range(200):
        await asyncio.sleep(0)
        if conn.state is ConnectionState.connected:
            break
    wf = WorkflowCollection(conn, folder=Path(tempfile.mkdtemp()))
    root._connection = conn
    return DocumentModel(KritaDocument.active(), conn, wf)

task = eventloop.run(stage())
while not task.done():
    app.processEvents()
model = task.result()
root.model_for_active_document = lambda: model
WelcomeWidget.requires_update = property(lambda s: False)
WelcomeWidget.has_news = property(lambda s: False)
ph._instance = ph.PromptHistory(None)  # in memory
ph._instance.add("a cozy cabin")
model.characters.add("Gina", "red ponytail")
model.regions.positive = "hello"

panel = DiffusionPanel()
panel.update_content()
pump()
gen = panel._generation
assert gen.tools_button.model is model

def texts(menu):
    return [a.text() for a in menu.actions() if a.text()]

menu = gen.tools_button._menu
menu.aboutToShow.emit()
assert "Remove background" in texts(menu) and "Comic panels..." in texts(menu), texts(menu)
assert "Background removal model" not in texts(menu)  # mock server has no models

from ai_diffusion.backend.comfy_workflow import ComfyObjectInfo
from ai_diffusion.settings import settings
files = ["birefnet.safetensors", "birefnet_v2_dis5k_bf16.safetensors", "birefnet_v2_lite_dis5k_bf16.safetensors"]
options = {"required": {"bg_removal_name": [files]}}
root.connection.client.models.node_inputs = ComfyObjectInfo({"LoadBackgroundRemovalModel": {"input": options}})
menu.aboutToShow.emit()
bg = next(a.menu() for a in menu.actions() if a.text() == "Background removal model")
assert [a.text() for a in bg.actions() if a.isChecked()] == ["BiRefNet v2 (fine detail: hair, wires)"]
next(a for a in bg.actions() if a.toolTip() == files[2]).trigger()
assert settings.background_removal_model == files[2]
menu.aboutToShow.emit()
bg = next(a.menu() for a in menu.actions() if a.text() == "Background removal model")
assert [a.toolTip() for a in bg.actions() if a.isChecked()] == [files[2]]
insert = next(a.menu() for a in menu.actions() if a.text() == "Insert character")
insert.actions()[0].trigger()
assert "@Gina" in model.regions.positive, model.regions.positive

prompt = gen.region_prompt._prompt
history = prompt._history_menu
history.aboutToShow.emit()
assert "Add this prompt to favorites" in texts(history), texts(history)
next(a for a in history.actions() if a.text() == "a cozy cabin").trigger()
assert model.regions.positive == "a cozy cabin"

improve = prompt._improve_menu
improve.aboutToShow.emit()
assert "Describe as tags" in texts(improve)

d = CharacterSheetDialog(model, gen.region_prompt)
d._add()
d._name.setText("Stella")
d._name.textEdited.emit("Stella")
assert [c.name for c in model.characters] == ["Gina", "Stella"]
d.close()

# "@" completes the names of characters
from ai_diffusion.ui.widget import TextPromptWidget

model.characters.add("Gina 2", "(old) design")
model.characters.add("Big Regina")
model.characters.add("Hidden").enabled = False

def type_text(widget, text):
    widget.text = ""
    for char in text:
        widget.insertPlainText(char)
    completer = widget._completer
    if not completer.is_active:
        return []
    rows = completer._completer.completionModel()
    return [rows.index(i, 0).data() for i in range(rows.rowCount())]

w = TextPromptWidget()
w.show()
assert type_text(w, "a photo of @") == ["Gina", "Stella", "Gina 2", "Big Regina"]
assert type_text(w, "@gin") == ["Gina", "Gina 2", "Big Regina"]
assert type_text(w, "@big re") == ["Big Regina"]
assert type_text(w, "@gina 2") == []  # complete
assert type_text(w, "@hid") == []
assert type_text(w, "mail@gin") == []
assert type_text(w, "@Gina walks") == []
type_text(w, "\U0001f600 a, @big r")
w._completer._completer.activated[str].emit("Big Regina")
assert w.text == "\U0001f600 a, @Big Regina", w.text
assert w.textCursor().atEnd() and not w._completer.is_active
w.is_negative = True  # not used in the negative prompt
assert type_text(w, "@gin") == []
w.close()

c = ComicPanelsDialog(model)
c._layout.setCurrentIndex(3)  # 2 x 2
c._panel_prompts.setPlainText("one\ntwo")
c._create()
assert len(comic.panel_regions(model)) == 4
pump()
assert not errors, errors
print("tools ok")
"""


def test_tools_menu_and_dialogs():
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", HOME=home)
        result = subprocess.run(
            [sys.executable, "-c", script, str(root_dir)],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            cwd=root_dir,
            check=False,
        )
    assert "tools ok" in result.stdout, result.stdout + result.stderr
