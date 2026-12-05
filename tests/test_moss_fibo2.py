import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_diffusion.backend import workflow
from ai_diffusion.backend.api import ConditioningInput, ControlInput, RegionInput, WorkflowKind
from ai_diffusion.backend.client import CheckpointInfo, ClientModels
from ai_diffusion.backend.comfy_client import ComfyClient, _find_loras
from ai_diffusion.backend.comfy_workflow import ComfyObjectInfo
from ai_diffusion.backend.resources import ControlMode, ResourceKind, UpscalerName, resource_id
from ai_diffusion.files import FileCollection, FileLibrary
from ai_diffusion.image import Bounds, Extent, Image
from ai_diffusion.settings import PerformanceSettings
from ai_diffusion.style import Arch, Style
from ai_diffusion.util import ensure

checkpoints = {
    Arch.moss: "moss_image_sft_bf16.safetensors",
    Arch.fibo2: "fibo2_dev_bf16.safetensors",
    Arch.fibo2_e: "fibo2_edit_turbo_bf16.safetensors",
}


def test_arch_from_string():
    # Model inspection doesn't know these models yet and reports "unknown"
    assert Arch.from_string("unknown", filename=checkpoints[Arch.moss]) is Arch.moss
    assert Arch.from_string("unknown", filename=checkpoints[Arch.fibo2]) is Arch.fibo2
    assert Arch.from_string("unknown", filename=checkpoints[Arch.fibo2_e]) is Arch.fibo2_e
    assert Arch.from_string("unknown", filename="something_else.safetensors") is None
    # Names used once inspection supports them
    assert Arch.from_string("moss-image") is Arch.moss
    assert Arch.from_string("fibo2", filename="Fibo2-Edit-Turbo.safetensors") is Arch.fibo2_e
    assert Arch.fibo2.supports_edit and not Arch.fibo2.is_edit
    assert Arch.fibo2_e.is_edit
    assert not Arch.moss.supports_edit


def node_info(clip_types: list[str]):
    clip_loader = {"input": {"required": {"type": [clip_types]}}}
    return ComfyObjectInfo({"CLIPLoader": clip_loader})


def client_models(arch: Arch, clip_types: list[str] | None = None):
    models = ClientModels()
    models.checkpoints = {
        checkpoints[arch]: CheckpointInfo(checkpoints[arch], arch, workflow.FileFormat.diffusion)
    }
    models.node_inputs = node_info(clip_types or ["flux2", arch.comfy_clip_type or ""])
    te = "qwen_3_5_9b" if arch is Arch.moss else "qwen_3vl_4b"
    te_file = "qwen3.5_9b_bf16.safetensors" if arch is Arch.moss else "qwen3vl_4b_bf16.safetensors"
    models.resources[resource_id(ResourceKind.text_encoder, Arch.all, te)] = te_file
    models.resources[resource_id(ResourceKind.vae, arch, "default")] = "flux2-vae.safetensors"
    for upscaler in UpscalerName:
        models.resources[resource_id(ResourceKind.upscaler, Arch.all, upscaler)] = upscaler.value
    return models


@pytest.mark.parametrize("arch", [Arch.moss, Arch.fibo2, Arch.fibo2_e])
def test_workload_requires_comfy_support(arch: Arch):
    def missing_for_arch(models: ClientModels):
        client = SimpleNamespace(models=models)
        missing = ComfyClient._check_workload(client, arch)  # type: ignore
        return [m for m in missing if m.arch is arch]  # ignore common models (upscalers etc.)

    assert missing_for_arch(client_models(arch)) == []

    missing = missing_for_arch(client_models(arch, clip_types=["flux2", "qwen_image"]))
    assert len(missing) == 1 and missing[0].kind is ResourceKind.node


def create(arch: Arch, kind: WorkflowKind, canvas: Image | Extent, cond: ConditioningInput):
    models = client_models(arch)
    style = Style(Path("default.json"))
    style.checkpoints = [checkpoints[arch]]
    style.cfg_scale = 3.0
    files = FileLibrary(FileCollection(), FileCollection())
    perf = PerformanceSettings()
    job = workflow.prepare(kind, canvas, cond, style, 1, models, files, perf, strength=1.0)
    w = workflow.create(job, models)
    return {id: node for id, node in w.root.items()}


def find(nodes: dict, class_type: str):
    return [n for n in nodes.values() if n["class_type"] == class_type]


def test_moss_generate():
    nodes = create(Arch.moss, WorkflowKind.generate, Extent(1024, 1024), ConditioningInput("cat"))
    assert find(nodes, "CLIPLoader")[0]["inputs"]["type"] == "moss_image"
    assert len(find(nodes, "EmptyFlux2LatentImage")) == 1
    assert len(find(nodes, "CLIPTextEncode")) >= 1


def test_fibo2_generate():
    nodes = create(Arch.fibo2, WorkflowKind.generate, Extent(1024, 768), ConditioningInput("cat"))
    assert find(nodes, "CLIPLoader")[0]["inputs"]["type"] == "fibo2"
    assert len(find(nodes, "EmptyFlux2LatentImage")) == 1
    encode = find(nodes, "TextEncodeFibo2")
    assert len(encode) == 1
    assert encode[0]["inputs"]["prompt"] == "cat"
    assert "vae" not in encode[0]["inputs"]
    assert not any(k.startswith("images.") for k in encode[0]["inputs"])
    assert len(find(nodes, "ReferenceLatent")) == 0


def test_fibo2_edit():
    cond = ConditioningInput("make the cat orange")
    cond.edit_reference = True
    image = Image.create(Extent(768, 512))
    nodes = create(Arch.fibo2_e, WorkflowKind.refine, image, cond)
    encode = find(nodes, "TextEncodeFibo2")
    assert len(encode) == 1
    assert "images.image_1" in encode[0]["inputs"]  # text encoder sees the input image
    # reference latent of the input image for positive and negative
    assert len(find(nodes, "ReferenceLatent")) == 2


def rect_mask(extent: Extent, rect: tuple[int, int, int, int]):
    from ai_diffusion.qt.QtGui import QColor, QPainter

    mask = Image.create(extent, fill=0)
    mask._qimage = mask._qimage.convertToFormat(mask._qimage.Format.Format_Grayscale8)
    painter = QPainter(mask._qimage)
    painter.fillRect(*rect, QColor(255, 255, 255))
    painter.end()
    assert mask.is_mask
    return mask


def test_mask_bounds():
    mask = rect_mask(Extent(400, 200), (100, 50, 200, 100))  # x, y, w, h
    x0, y0, x1, y1 = ensure(workflow.mask_bounds(mask))
    assert x0 == pytest.approx(0.25, abs=0.01) and x1 == pytest.approx(0.75, abs=0.01)
    assert y0 == pytest.approx(0.25, abs=0.01) and y1 == pytest.approx(0.75, abs=0.01)
    assert workflow.mask_bounds(rect_mask(Extent(64, 64), (0, 0, 0, 0))) is None


def test_layout_prompt():
    boxes = [
        ("a red fox", (0.0, 0.5, 0.5, 1.0)),
        ('a neon sign saying "OPEN 24/7"', (0.5, 0.0, 1.0, 0.25)),
    ]
    layout = json.loads(workflow.layout_prompt(" forest at night ", boxes, Extent(1024, 768)))
    assert layout["summary"] == {"caption": "forest at night"}
    assert layout["bbox_coord_space"] == "abs_centralized" and layout["bbox_format"] == "yxyx"
    fox, sign = layout["items"]
    assert fox == {"label": "object", "caption": "a red fox", "bbox": [0, -512, 384, 0]}
    assert sign["label"] == "text" and sign["text"] == "OPEN 24/7"
    assert sign["bbox"] == [-384, 0, -192, 512]


def test_moss_regions_layout():
    canvas = Extent(1024, 1024)
    left = rect_mask(canvas, (0, 0, 512, 1024))
    sign = rect_mask(canvas, (600, 100, 300, 200))
    background = rect_mask(canvas, (512, 0, 512, 1024))
    cond = ConditioningInput("a cozy street, night")
    cond.regions = [
        RegionInput(background, Bounds(0, 0, 1024, 1024), "a cozy street, night"),
        RegionInput(left, Bounds(0, 0, 512, 1024), "a red fox, a cozy street", caption="a red fox"),
        RegionInput(
            sign,
            Bounds(600, 100, 300, 200),
            'neon sign "OPEN", a cozy street',
            caption='neon sign "OPEN"',
        ),
    ]
    nodes = create(Arch.moss, WorkflowKind.generate, canvas, cond)
    assert not any(
        "Attention" in n["class_type"] or "Region" in n["class_type"] for n in nodes.values()
    )
    texts = [n["inputs"]["text"] for n in find(nodes, "CLIPTextEncode")]
    layout = json.loads(next(t for t in texts if t.startswith("{")))
    assert layout["summary"]["caption"] == "a cozy street, night"
    fox, neon = layout["items"]
    assert fox["caption"] == "a red fox" and fox["label"] == "object"
    assert neon["label"] == "text" and neon["text"] == "OPEN"
    latent = find(nodes, "EmptyFlux2LatentImage")[0]["inputs"]
    w, h = latent["width"], latent["height"]
    assert fox["bbox"] == [-(h // 2), -(w // 2), h - h // 2, 0]


def test_moss_regions_cover_whole_canvas():
    # Without leftover area there is no background region, the first region is a box too
    canvas = Extent(1024, 1024)
    left = rect_mask(canvas, (0, 0, 512, 1024))
    right = rect_mask(canvas, (512, 0, 512, 1024))
    cond = ConditioningInput("two animals in a meadow")
    cond.regions = [
        RegionInput(left, Bounds(0, 0, 512, 1024), "a red fox, a meadow", caption="a red fox"),
        RegionInput(
            right, Bounds(512, 0, 512, 1024), "a white owl, a meadow", caption="a white owl"
        ),
    ]
    nodes = create(Arch.moss, WorkflowKind.generate, canvas, cond)
    texts = [n["inputs"]["text"] for n in find(nodes, "CLIPTextEncode")]
    layout = json.loads(next(t for t in texts if t.startswith("{")))
    assert [item["caption"] for item in layout["items"]] == ["a red fox", "a white owl"]


@pytest.mark.parametrize("arch", [Arch.fibo2, Arch.fibo2_e])
def test_fibo2_large_canvas_generates_at_trained_resolution(arch: Arch):
    from ai_diffusion.backend.resolution import prepare_diffusion_input

    style = Style(Path("default.json"))
    perf = PerformanceSettings()
    image = Image.create(Extent(2048, 2048))
    scaled, image, _ = prepare_diffusion_input(Extent(2048, 2048), image, arch, style, perf)
    assert scaled.initial.pixel_count <= 1088**2 and scaled.initial.pixel_count >= 832**2
    assert scaled.target == Extent(2048, 2048)
    if arch.is_edit:  # single pass, input image is scaled down, result scaled up to the canvas
        assert scaled.desired == scaled.initial and image and image.extent == scaled.initial


def test_fibo2_edit_large_canvas_workflow():
    cond = ConditioningInput("make the jacket red")
    cond.edit_reference = True
    nodes = create(Arch.fibo2_e, WorkflowKind.refine, Image.create(Extent(2048, 2048)), cond)
    encoded = find(nodes, "VAEEncode")
    assert len(encoded) == 1
    decoded = find(nodes, "VAEDecode")[0]
    scales = [
        n for n in nodes.values() if "Scale" in n["class_type"] or "Upscale" in n["class_type"]
    ]
    assert scales, "result should be scaled back up to the canvas"
    assert decoded


# MOSS-Image control: the official color/depth adapter and the edit-style control LoRAs

square = Extent(1024, 1024)

moss_control_loras = {
    "color_depth": "moss/moss_image_color_depth_control.safetensors",
    ControlMode.canny_edge: "moss/moss_image_sft_canny_control_lora.safetensors",
    ControlMode.depth: "moss/moss_image_sft_depth_control_lora.safetensors",
    ControlMode.pose: "moss/moss_image_sft_pose_control_lora.safetensors",
    ControlMode.scribble: "moss/moss_image_sft_scribble_control_lora.safetensors",
}


def moss_models(*keys: ControlMode | str, control_node=True):
    models = client_models(Arch.moss)
    if control_node:  # MOSSImageControl, ComfyUI 0.46
        models.node_inputs.nodes["MOSSImageControl"] = {"input": {"required": {}}}
    found = _find_loras([moss_control_loras[k] for k in keys])
    models.resources.update({k: v for k, v in found.items() if v})
    return models


def create_moss(
    cond: ConditioningInput,
    models: ClientModels,
    kind=WorkflowKind.generate,
    canvas: Image | Extent = square,
):
    style = Style(Path("default.json"))
    style.checkpoints = [checkpoints[Arch.moss]]
    style.cfg_scale = 3.0
    files = FileLibrary(FileCollection(), FileCollection())
    perf = PerformanceSettings()
    job = workflow.prepare(kind, canvas, cond, style, 1, models, files, perf, strength=1.0)
    return workflow.create(job, models).root


def source(nodes: dict, link):
    return nodes[link[0]]


def control_image(extent=square):
    return Image.create(extent, fill=0)


def test_moss_control_models_found():
    models = moss_models("color_depth", ControlMode.canny_edge, ControlMode.depth)
    md = workflow.ModelDict(models, ResourceKind.controlnet, Arch.moss)
    adapter = moss_control_loras["color_depth"]
    # the official adapter takes depth and segmentation, before the depth control LoRA
    assert md.find_control(ControlMode.depth) == adapter
    assert md.find_control(ControlMode.segmentation) == adapter
    assert md.find_control(ControlMode.canny_edge) == moss_control_loras[ControlMode.canny_edge]
    assert md.find_control(ControlMode.pose) is None
    # without the adapter the depth control LoRA is used
    md = workflow.ModelDict(moss_models(ControlMode.depth), ResourceKind.controlnet, Arch.moss)
    assert md.find_control(ControlMode.depth) == moss_control_loras[ControlMode.depth]
    assert md.moss_adapter(ControlMode.depth) is None
    # an older ComfyUI without the MOSSImageControl node uses the control LoRA
    models = moss_models("color_depth", ControlMode.depth, control_node=False)
    md = workflow.ModelDict(models, ResourceKind.controlnet, Arch.moss)
    assert md.find_control(ControlMode.depth) == moss_control_loras[ControlMode.depth]
    assert md.find_control(ControlMode.segmentation) is None
    # soft edge uses the scribble LoRA (trained on HED soft edges)
    md = workflow.ModelDict(moss_models(ControlMode.scribble), ResourceKind.controlnet, Arch.moss)
    assert md.find_control(ControlMode.soft_edge) == moss_control_loras[ControlMode.scribble]


def test_moss_depth_adapter():
    cond = ConditioningInput("a castle on a hill")
    cond.control = [ControlInput(ControlMode.depth, control_image(), 0.8, (0.0, 0.6))]
    nodes = create_moss(cond, moss_models("color_depth", ControlMode.depth))

    loras = find(nodes, "LoraLoaderModelOnly")
    assert [n["inputs"]["lora_name"] for n in loras] == [moss_control_loras["color_depth"]]
    assert loras[0]["inputs"]["strength_model"] == pytest.approx(1.0)
    control = find(nodes, "MOSSImageControl")
    assert len(control) == 1
    inputs = control[0]["inputs"]
    assert inputs["strength"] == pytest.approx(0.8)
    assert (inputs["start_percent"], inputs["end_percent"]) == (0.0, 0.6)
    assert "depth_map" in inputs and "color_map" not in inputs
    assert source(nodes, inputs["positive"])["class_type"] == "CLIPTextEncode"
    assert len(find(nodes, "TextEncodeMOSSImageEdit")) == 0
    # the sampler gets the conditioning with the maps
    sampler = find(nodes, "SamplerCustomAdvanced")[0]["inputs"]
    guider = source(nodes, sampler["guider"])["inputs"]
    assert source(nodes, guider["positive"])["class_type"] == "MOSSImageControl"


def test_moss_depth_and_color_map_share_the_adapter():
    cond = ConditioningInput("a castle on a hill")
    cond.control = [
        ControlInput(ControlMode.depth, control_image(), 1.0, (0.0, 0.5)),
        ControlInput(ControlMode.segmentation, control_image(), 0.6, (0.1, 0.8)),
    ]
    nodes = create_moss(cond, moss_models("color_depth"))
    control = find(nodes, "MOSSImageControl")
    assert len(control) == 1
    inputs = control[0]["inputs"]
    assert "depth_map" in inputs and "color_map" in inputs
    assert inputs["strength"] == pytest.approx(1.0)
    assert (inputs["start_percent"], inputs["end_percent"]) == (0.0, 0.8)
    assert len(find(nodes, "LoraLoaderModelOnly")) == 1


def test_moss_canny_control_lora():
    cond = ConditioningInput("a sports car", negative="blurry")
    cond.control = [ControlInput(ControlMode.canny_edge, control_image(), 0.9)]
    nodes = create_moss(cond, moss_models("color_depth", ControlMode.canny_edge))

    loras = find(nodes, "LoraLoaderModelOnly")
    assert [n["inputs"]["lora_name"] for n in loras] == [moss_control_loras[ControlMode.canny_edge]]
    assert loras[0]["inputs"]["strength_model"] == pytest.approx(0.9)
    assert len(find(nodes, "MOSSImageControl")) == 0

    encodes = find(nodes, "TextEncodeMOSSImageEdit")
    assert sorted(n["inputs"]["prompt"] for n in encodes) == ["a sports car", "blurry"]
    for encode in encodes:
        inputs = encode["inputs"]
        assert inputs["edit_format"] == "ai-toolkit"
        assert source(nodes, inputs["vae"])["class_type"] == "VAELoader"
        # canvas control layers have black lines on white, the LoRA wants white on black
        assert source(nodes, inputs["images.image_0"])["class_type"] == "ImageInvert"
    assert not any(n["inputs"].get("text") == "a sports car" for n in find(nodes, "CLIPTextEncode"))


def test_moss_depth_control_lora_without_adapter():
    cond = ConditioningInput("a forest")
    cond.control = [ControlInput(ControlMode.depth, control_image())]
    nodes = create_moss(cond, moss_models(ControlMode.depth))
    assert len(find(nodes, "MOSSImageControl")) == 0
    encode = find(nodes, "TextEncodeMOSSImageEdit")[0]["inputs"]
    assert source(nodes, encode["images.image_0"])["class_type"] != "ImageInvert"
    assert find(nodes, "LoraLoaderModelOnly")[0]["inputs"]["lora_name"].endswith(
        "depth_control_lora.safetensors"
    )


def test_moss_control_lora_and_adapter_together():
    cond = ConditioningInput("a dancer")
    cond.control = [
        ControlInput(ControlMode.pose, control_image()),
        ControlInput(ControlMode.depth, control_image()),
    ]
    nodes = create_moss(cond, moss_models("color_depth", ControlMode.pose))
    names = [n["inputs"]["lora_name"] for n in find(nodes, "LoraLoaderModelOnly")]
    assert sorted(names) == sorted([
        moss_control_loras[ControlMode.pose],
        moss_control_loras["color_depth"],
    ])
    assert len(find(nodes, "TextEncodeMOSSImageEdit")) == 2  # positive and (empty) negative
    assert len(find(nodes, "MOSSImageControl")) == 1


def test_moss_two_control_loras_fail():
    cond = ConditioningInput("a dancer")
    cond.control = [
        ControlInput(ControlMode.pose, control_image()),
        ControlInput(ControlMode.canny_edge, control_image()),
    ]
    with pytest.raises(RuntimeError, match="cannot be used together"):
        create_moss(cond, moss_models(ControlMode.pose, ControlMode.canny_edge))


def test_moss_control_model_missing():
    cond = ConditioningInput("a dancer")
    cond.control = [ControlInput(ControlMode.normal, control_image())]
    with pytest.raises(RuntimeError, match="not found"):
        create_moss(cond, moss_models("color_depth"))


def test_moss_control_lora_with_regions():
    canvas = Extent(1024, 1024)
    cond = ConditioningInput("a street at night")
    cond.regions = [
        RegionInput(rect_mask(canvas, (0, 0, 1024, 1024)), Bounds(0, 0, 1024, 1024), "street"),
        RegionInput(
            rect_mask(canvas, (0, 0, 512, 1024)), Bounds(0, 0, 512, 1024), "fox", caption="a fox"
        ),
    ]
    cond.regions[1].control = [ControlInput(ControlMode.canny_edge, control_image())]
    nodes = create_moss(cond, moss_models(ControlMode.canny_edge))
    encode = find(nodes, "TextEncodeMOSSImageEdit")[0]["inputs"]
    layout = json.loads(encode["prompt"])  # region boxes still become the layout prompt
    assert layout["items"][0]["caption"] == "a fox"


def test_moss_control_lora_map_at_generation_size():
    # large canvases are generated smaller first: the map must have the size of that pass
    canvas = Extent(3072, 3072)
    cond = ConditioningInput("a mountain")
    cond.control = [ControlInput(ControlMode.pose, control_image(canvas))]
    nodes = create_moss(cond, moss_models(ControlMode.pose), canvas=canvas)
    latent = find(nodes, "EmptyFlux2LatentImage")[0]["inputs"]
    encode = find(nodes, "TextEncodeMOSSImageEdit")[0]["inputs"]
    image = source(nodes, encode["images.image_0"])
    assert (latent["width"], latent["height"]) != (canvas.width, canvas.height)
    assert image["class_type"] == "HintImageEnchance"  # how control images are scaled
    size = (image["inputs"]["image_gen_width"], image["inputs"]["image_gen_height"])
    assert size == (latent["width"], latent["height"])


def test_moss_control_lora_refine():
    cond = ConditioningInput("a watercolor city")
    cond.control = [ControlInput(ControlMode.scribble, control_image())]
    nodes = create_moss(
        cond, moss_models(ControlMode.scribble), WorkflowKind.refine, control_image()
    )
    assert len(find(nodes, "TextEncodeMOSSImageEdit")) == 2
    assert find(nodes, "LoraLoaderModelOnly")[0]["inputs"]["lora_name"].endswith(
        "scribble_control_lora.safetensors"
    )
