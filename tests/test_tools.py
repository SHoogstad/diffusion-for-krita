"""Prompt history, character sheet, comic pages, Remove Background and Describe Image."""

from __future__ import annotations

import asyncio
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from krita import Krita

from ai_diffusion.backend import workflow
from ai_diffusion.backend.api import ConditioningInput, RegionInput, WorkflowKind
from ai_diffusion.backend.client import ClientEvent, ClientMessage, ClientModels
from ai_diffusion.backend.comfy_workflow import ComfyObjectInfo
from ai_diffusion.backend.resources import Arch, ResourceKind, optional_models
from ai_diffusion.document import KritaDocument
from ai_diffusion.image import Bounds, Extent, Image, ImageCollection
from ai_diffusion.layer import LayerType
from ai_diffusion.model import comic, prompt_enhance
from ai_diffusion.model.characters import CharacterLibrary, CharacterSheet
from ai_diffusion.model.connection import Connection
from ai_diffusion.model.custom_workflow import WorkflowCollection
from ai_diffusion.model.jobs import JobKind, JobState
from ai_diffusion.model.model import DocumentModel, cutout_mask
from ai_diffusion.model.prompt_history import PromptHistory, menu_label
from ai_diffusion.persistence import ModelSync
from ai_diffusion.qt.QtCore import Qt
from ai_diffusion.settings import settings

from .conftest import qtapp
from .test_model import _model_env, _wait_for_enqueue, _wait_for_job_state


@pytest.fixture()
def workflows_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "workflows"
    folder.mkdir()
    return folder


# Prompt history


def test_prompt_history(tmp_path: Path):
    path = tmp_path / "history.json"
    history = PromptHistory(path)
    history.add("a cat", "", "  a dog  ")
    assert history.recent == ["a cat", "a dog"]
    history.add("a dog")
    assert history.recent == ["a dog", "a cat"], "used again moves to the front"
    history.set_favorite("a cat", True)
    assert history.is_favorite(" a cat ")
    for i in range(PromptHistory.max_recent + 5):
        history.add(f"prompt {i}")
    assert len(history.recent) == PromptHistory.max_recent

    loaded = PromptHistory(path)
    assert loaded.favorites == ["a cat"], "favorites survive pruning and are saved"
    assert loaded.recent == history.recent

    loaded.remove("a cat")
    loaded.clear_recent()
    assert loaded.favorites == [] and loaded.recent == []
    assert json.loads(path.read_text()) == {"favorites": [], "recent": []}


def test_prompt_history_bad_file(tmp_path: Path):
    path = tmp_path / "history.json"
    path.write_text("{not json")
    history = PromptHistory(path)
    assert history.recent == [] and history.favorites == []
    history.add("still works")
    assert PromptHistory(path).recent == ["still works"]


def test_menu_label():
    assert menu_label("a\n  b") == "a b"
    assert menu_label("x" * 100, 10) == "x" * 9 + "…"
    assert menu_label("salt & pepper") == "salt && pepper"


# Character sheet


def _sheet():
    sheet = CharacterSheet()
    gina = sheet.add("Gina", "tall woman, red ponytail")
    gina.loras = "<lora:gina:0.8>"
    gina.reference = "Gina ref"
    sheet.add("Gina Two", "her sister")
    style = sheet.add("Style", "black and white manga, screentones")
    style.always = True
    return sheet


def test_character_expand():
    sheet = _sheet()
    layers = ["Gina ref", "Background"]
    text = sheet.expand("@gina hugs @Gina Two, @Nobody", Arch.moss, layers)
    assert text == (
        "Gina (tall woman, red ponytail) <layer:Gina ref> <lora:gina:0.8> hugs "
        "Gina Two (her sister), @Nobody"
    )
    sd = sheet.expand("@Gina", Arch.sdxl, [])
    assert sd == "Gina, tall woman, red ponytail <lora:gina:0.8>", "no ( ) emphasis, no missing ref"
    assert [c.name for c in sheet.mentions("@Gina Two and @gina")] == ["Gina Two", "Gina"]


def test_character_apply():
    sheet = _sheet()
    mask = Image.create(Extent(8, 8))
    cond = ConditioningInput(
        "@Gina in a gym",
        regions=[RegionInput(mask, Bounds(0, 0, 8, 8), "@Gina Two waves", caption="@Gina Two")],
    )
    sheet.apply(cond, Arch.moss, [])
    style = "black and white manga, screentones"
    assert cond.positive == f"Gina (tall woman, red ponytail) <lora:gina:0.8> in a gym, {style}"
    assert cond.regions[0].positive == f"Gina Two (her sister) waves, {style}"
    assert cond.regions[0].caption == "Gina Two (her sister)"

    sheet.find("Style").enabled = False  # type: ignore
    empty = sheet.apply(ConditioningInput(""), Arch.moss, [])
    assert empty.positive == ""


def test_character_sheet_signals():
    sheet = CharacterSheet()
    changes = []
    sheet.modified.connect(lambda obj, name: changes.append(name))
    c = sheet.add()
    assert c.name == "Character 1" and sheet._library.unique_name() == "Character 2"
    c.description = "x"
    sheet.remove(c)
    assert changes == ["characters", "description", "characters"]
    assert len(sheet) == 0


def test_character_library(tmp_path: Path):
    path = tmp_path / "data" / "characters.json"
    doc1, doc2 = (CharacterSheet(library) for library in [CharacterLibrary(path)] * 2)
    gina = doc1.add("Gina", "red ponytail")
    changes = []
    doc2.modified.connect(lambda obj, name: changes.append(name))
    gina.loras = "<lora:gina:0.8>"
    assert changes == ["loras"]
    other = doc2.find("gina")
    assert other and other is not gina and other.loras == "<lora:gina:0.8>"

    # how the character is used is up to each document
    gina.always, gina.reference, gina.enabled = True, "Gina ref", False
    assert (other.always, other.reference, other.enabled) == (False, "", True)

    # a new session
    doc3 = CharacterSheet(CharacterLibrary(path))
    loaded = [(c.name, c.description, c.loras, c.always) for c in doc3]
    assert loaded == [("Gina", "red ponytail", "<lora:gina:0.8>", False)]

    doc2.remove(other)
    assert len(doc1) == 0 and len(doc2) == 0
    assert len(CharacterLibrary(path)) == 0


def test_character_library_bad_file(tmp_path: Path):
    path = tmp_path / "characters.json"
    path.write_text("not json")
    library = CharacterLibrary(path)
    assert len(library) == 0
    library.add("Gina")
    assert [c.name for c in CharacterLibrary(path)] == ["Gina"]
    assert (tmp_path / "characters.json.broken").read_text() == "not json"


def test_character_document_state():
    sheet = CharacterSheet()
    sheet.add("Gina", "red ponytail", "<lora:gina>").reference = "Gina ref"
    sheet.add("Stella", "tall").enabled = False
    sheet.add("Unused", "not in the document")
    sheet.add("Manga", "black and white").always = True
    state = sheet.serialize(["@gina in a gym"])
    assert [e["name"] for e in state] == ["Gina", "Stella", "Manga"]
    assert "description" not in state[1], "only characters the document uses are copied"

    # other computer: gets the characters which the document uses
    other = CharacterSheet()
    other.deserialize(state)
    assert [c.name for c in other] == ["Gina", "Manga"]
    gina, manga = other
    assert (gina.description, gina.loras) == ("red ponytail", "<lora:gina>")
    assert gina.reference == "Gina ref" and manga.always

    # same computer: the document gets changes which were made in the meantime
    library = CharacterLibrary()
    library.add("Gina", "blue ponytail")
    library.add("Stella", "tall")
    again = CharacterSheet(library)
    again.deserialize(state)
    assert [c.name for c in again] == ["Gina", "Stella", "Manga"]
    assert again[0].description == "blue ponytail" and again[0].reference == "Gina ref"
    assert not again[1].enabled


def test_character_old_documents():
    # Documents used to have their own characters
    def entry(name: str, description: str, **settings):
        base = {"name": name, "description": description, "loras": "", "reference": ""}
        return {**base, "always": False, "enabled": True, **settings}

    library = CharacterLibrary()
    CharacterSheet(library).deserialize([entry("Gina", "red ponytail"), entry("", "")])
    assert [c.name for c in library] == ["Gina"]

    old = [entry("Gina", "red ponytail", always=True), entry("gina", "blonde", reference="ref")]
    for _ in range(2):  # opened twice without saving it
        doc = CharacterSheet(library)
        doc.deserialize(old)
        found = [(c.name, c.description, c.always, c.reference) for c in doc]
        assert found == [("Gina", "red ponytail", True, ""), ("gina 2", "blonde", False, "ref")]


# Comic


def test_parse_rows():
    assert comic.parse_rows("2, 1,3") == (2, 1, 3)
    for bad in ("", "0", "2, 9", "a"):
        with pytest.raises(ValueError):
            comic.parse_rows(bad)


def test_panel_bounds():
    extent = Extent(1000, 1400)
    panels = comic.panel_bounds(extent, (2, 1, 2), margin=40, gutter=20)
    assert len(panels) == 5
    canvas = Bounds(40, 40, 920, 1320)
    for a in panels:
        assert Bounds.intersection(a, canvas) == a, "inside the margins"
        for b in panels:
            if a is not b:
                assert Bounds.intersection(a, b).area == 0, "panels don't overlap"
    assert panels[0].y == panels[1].y < panels[2].y < panels[3].y
    assert panels[2].width == 920, "a single panel spans the row"
    assert panels[1].x + panels[1].width == 960
    with pytest.raises(ValueError):
        comic.panel_bounds(Extent(100, 100), (8,), margin=10, gutter=20)


@pytest.mark.parametrize("kind", list(comic.BubbleKind))
def test_bubble_svg(kind: comic.BubbleKind):
    svg = comic.bubble_svg(Extent(800, 600), Bounds(100, 50, 300, 150), "Hello <there> & you", kind)
    root = ET.fromstring(svg)  # well-formed, text is escaped
    texts = "".join(root.itertext())
    assert "Hello" in texts and "<there>" in texts


def test_border_svg():
    panels = [Bounds(10, 10, 100, 100), Bounds(120, 10, 100, 100)]
    root = ET.fromstring(comic.border_svg(Extent(230, 120), panels, 4))
    ns = "{http://www.w3.org/2000/svg}"
    assert len(root.findall(f"{ns}rect")) == 2
    assert root.find(f"{ns}path").get("fill-rule") == "evenodd"  # type: ignore


def test_wrap_text():
    assert comic.wrap_text("one two three four", 9) == ["one two", "three", "four"]
    assert comic.wrap_text("a\nb", 10) == ["a", "b"]


@qtapp
async def test_comic_page(workflows_dir: Path):
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        regions = comic.create_page(model, (2, 1), 16, 8, 3, "comic page", ["first", "second"])
        assert len(regions) == 3
        assert [r.positive for r in regions] == ["first", "second", ""]
        assert model.regions.positive == "comic page"
        border = [l for l in model.layers.all if l.name == comic.border_layer_name]
        assert len(border) == 1 and border[0].type is LayerType.vector

        comic.create_page(model, (1,), 16, 8, 3)  # again: one border layer, not two
        assert len([l for l in model.layers.all if l.name == comic.border_layer_name]) == 1

        ordered = comic.panel_regions(model)
        assert len(ordered) == 4 and set(regions) <= set(ordered)

        count = comic.generate_panels(model)
        assert count == 4
        inputs = await _wait_for_enqueue(client, count)
        assert all(i.kind is WorkflowKind.inpaint for i in inputs), "each panel on its own"

        layer = comic.add_bubble(model, "Hi!", comic.BubbleKind.speech, None)
        assert layer.name == comic.bubble_layer_name and layer.type is LayerType.vector
        again = comic.add_bubble(model, "Bye", comic.BubbleKind.caption, Bounds(0, 0, 100, 40))
        assert again == layer, "bubbles share one text layer"


@qtapp
async def test_generate_region_ignores_active_layer(workflows_dir: Path):
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        region = model.regions.create_box_region("panel", Bounds(64, 64, 128, 128), 0xFF00FF00)
        model.layers.active = model.layers.root
        layer = region.first_layer
        assert layer is not None
        model.generate_region(layer)
        (input,) = await _wait_for_enqueue(client, 1)
        assert input.kind is WorkflowKind.inpaint
        assert input.conditioning and "panel" in input.conditioning.positive


@qtapp
async def test_generate_with_character(workflows_dir: Path):
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        model.characters.add("Gina", "red ponytail")
        model.regions.positive = "@Gina lifting weights"
        model.generate()
        (input,) = await _wait_for_enqueue(client, 1)
        assert input.conditioning is not None
        assert "Gina, red ponytail lifting weights" in input.conditioning.positive


@qtapp
async def test_characters_persist(workflows_dir: Path):
    krita_doc = Krita.instance().openDocument("test")
    Krita.instance().setActiveDocument(krita_doc)
    doc = KritaDocument.active()
    assert doc is not None
    model = DocumentModel(doc, Connection(), WorkflowCollection(Connection(), workflows_dir))
    c = model.characters.add("Gina", "red ponytail")
    c.loras, c.reference, c.always = "<lora:g:1>", "Ref", True
    ModelSync(model)._save()

    doc2 = KritaDocument(krita_doc, None)
    model2 = DocumentModel(doc2, Connection(), WorkflowCollection(Connection(), workflows_dir))
    ModelSync(model2)
    (loaded,) = list(model2.characters)
    assert (loaded.name, loaded.description, loaded.loras) == ("Gina", "red ponytail", "<lora:g:1>")
    assert loaded.reference == "Ref" and loaded.always and loaded.enabled


# Remove Background


def test_background_removal_models():
    models = ClientModels()
    assert models.default_background_removal is None
    options = {"required": {"bg_removal_name": [["other.pth", "birefnet.safetensors"]]}}
    models.node_inputs = ComfyObjectInfo({"LoadBackgroundRemovalModel": {"input": options}})
    assert models.background_removal == ["other.pth", "birefnet.safetensors"]
    assert models.default_background_removal == "birefnet.safetensors"
    assert any(m.kind is ResourceKind.background_removal for m in optional_models)


V2_FILES = [
    "birefnet.safetensors",
    "birefnet_v2_cod_bf16.safetensors",
    "birefnet_v2_dis5k_bf16.safetensors",
    "birefnet_v2_hrsod_bf16.safetensors",
    "birefnet_v2_lite_dis5k_bf16.safetensors",
]


def _bg_models(files: list[str]):
    models = ClientModels()
    options = {"required": {"bg_removal_name": [files]}}
    models.node_inputs = ComfyObjectInfo({"LoadBackgroundRemovalModel": {"input": options}})
    return models


def test_background_removal_v2_default():
    assert _bg_models(V2_FILES).default_background_removal == "birefnet_v2_dis5k_bf16.safetensors"
    lite = ["birefnet.safetensors", "birefnet_v2_lite_dis5k_bf16.safetensors"]
    assert _bg_models(lite).default_background_removal == lite[1]
    special = ["birefnet.safetensors", "birefnet_v2_cod_bf16.safetensors"]
    assert _bg_models(special).default_background_removal == "birefnet.safetensors"
    assert _bg_models([
        "birefnet_v2_hrsod_bf16.safetensors",
        "x.pth",
    ]).default_background_removal == ("birefnet_v2_hrsod_bf16.safetensors")


def test_background_removal_choice():
    models = _bg_models(V2_FILES)
    assert models.background_removal_model("") == "birefnet_v2_dis5k_bf16.safetensors"
    assert models.background_removal_model("birefnet_v2_cod_bf16.safetensors") == (
        "birefnet_v2_cod_bf16.safetensors"
    )
    # chosen file not on this server: fall back to the default
    assert (
        models.background_removal_model("gone.safetensors") == "birefnet_v2_dis5k_bf16.safetensors"
    )
    assert ClientModels().background_removal_model("birefnet.safetensors") is None


def test_background_removal_labels():
    labels = [ClientModels.background_removal_label(f) for f in V2_FILES]
    assert labels[0] == "BiRefNet v1"
    assert all(label.startswith("BiRefNet v2") for label in labels[1:])
    assert len(set(labels)) == len(labels)
    assert ClientModels.background_removal_label("rmbg-2.0.safetensors") == "rmbg-2.0"


def test_background_removal_v2_downloads():
    files = {
        f.name: f.url
        for m in optional_models
        if m.kind is ResourceKind.background_removal
        for f in m.files
    }
    for name in V2_FILES:
        assert name in files
        assert (
            len(next(m for m in optional_models if m.files[0].name == name).files[0].sha256) == 64
        )
    assert "Comfy-Org/BiRefNet-v2" in files["birefnet_v2_dis5k_bf16.safetensors"]


def test_remove_background_workflow():
    image = Image.create(Extent(64, 48), fill=Qt.GlobalColor.white)
    input = workflow.prepare_remove_background(image, "birefnet.safetensors")
    assert input.cost == 1
    w = workflow.create(input, ClientModels())
    nodes = {n["class_type"]: n for n in w.root.values()}
    assert (
        nodes["LoadBackgroundRemovalModel"]["inputs"]["bg_removal_name"] == "birefnet.safetensors"
    )
    assert "RemoveBackground" in nodes and "MaskToImage" in nodes


def test_cutout_mask():
    result = Image.create(Extent(4, 4), fill=Qt.GlobalColor.white)
    mask = cutout_mask(result, Bounds(2, 2, 4, 4), Bounds(0, 0, 8, 8))
    assert mask.is_mask and mask.extent == Extent(8, 8)
    assert mask.pixel(3, 3) == 255 and mask.pixel(0, 0) == 0


@qtapp
async def test_remove_background(workflows_dir: Path):
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        model.remove_background()  # no model on the server
        assert "background removal" in model.error.message.lower()

        options = {"required": {"bg_removal_name": [["birefnet.safetensors"]]}}
        client.models.node_inputs = ComfyObjectInfo({
            "LoadBackgroundRemovalModel": {"input": options}
        })
        bounds = Bounds(10, 20, 64, 32)
        layer = model.layers.create("subject", Image.create(bounds.extent, fill=0xFFFF0000), bounds)
        model.layers.active = layer
        job = model.remove_background()
        assert job is not None and job.kind is JobKind.remove_background
        (input,) = await _wait_for_enqueue(client, 1)
        assert input.kind is WorkflowKind.remove_background
        assert input.tool_model == "birefnet.safetensors"

        # the chosen model is used when the server has it
        client.models.node_inputs = _bg_models(V2_FILES).node_inputs
        try:
            settings.background_removal_model = "birefnet_v2_lite_dis5k_bf16.safetensors"
            assert model.remove_background() is not None
            (_, chosen) = await _wait_for_enqueue(client, 2)
            assert chosen.tool_model == "birefnet_v2_lite_dis5k_bf16.safetensors"
        finally:
            settings.background_removal_model = ""
        assert input.image.extent == bounds.extent
        await asyncio.sleep(0)
        assert job.id is not None

        result = ImageCollection([Image.create(bounds.extent, fill=Qt.GlobalColor.white)])
        client.push(ClientMessage(ClientEvent.finished, job.id, images=result))
        await _wait_for_job_state(job, JobState.finished)
        masks = [l for l in layer.child_layers if l.type is LayerType.transparency]
        assert len(masks) == 1
        assert model.jobs.find(job.id) is None, "tool jobs don't stay in the history"


# Describe Image


def test_clean_tags():
    text = "1. 1girl\n2. long_hair, Long hair\n- red eyes.\n:)"
    assert prompt_enhance.clean_tags(text) == "1girl, long hair, red eyes, :)"


def test_describe_request():
    tags = prompt_enhance.describe_request(prompt_enhance.DescribeMode.tags)
    assert "Danbooru" in tags.system and tags.options.vision
    sd = prompt_enhance.describe_request(prompt_enhance.DescribeMode.prompt, Arch.sdxl)
    moss = prompt_enhance.describe_request(prompt_enhance.DescribeMode.prompt, Arch.moss)
    assert "comma-separated" in sd.system and "sentences" in moss.system


@qtapp
async def test_describe_image(workflows_dir: Path, monkeypatch):
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        await asyncio.sleep(0)  # let _handle_messages start before disconnect
        client.models.text_encoders = ["qwen3.5_4b_int8.safetensors"]
        client.models.node_inputs = ComfyObjectInfo({"TextGenerateV2": {}, "CLIPLoader": {}})
        calls = []

        async def fake_generate(request, prompt, extent, llm, images, labels, client):
            calls.append((request, llm, images))
            return "<think>hmm</think>1girl, long_hair, 1girl"

        monkeypatch.setattr(prompt_enhance, "_comfy_generate", fake_generate)
        monkeypatch.setattr(prompt_enhance.settings, "prompt_enhancer_llm", "")
        image = Image.create(Extent(512, 256), fill=Qt.GlobalColor.gray)
        mode = prompt_enhance.DescribeMode.tags
        result = await prompt_enhance.describe_image(image, mode, model.style, client)
        assert result == "1girl, long hair"
        __, llm, images = calls[0]
        assert llm.file == "qwen3.5_4b_int8.safetensors"
        assert len(images) == 1 and images[0].extent == Extent(512, 256)
        assert model.describe_bounds() == Bounds(0, 0, *model.document.extent)
