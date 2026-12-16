import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_diffusion.backend import workflow
from ai_diffusion.backend.api import ConditioningInput, ControlInput, WorkflowKind
from ai_diffusion.backend.client import CheckpointInfo, ClientModels
from ai_diffusion.backend.comfy_client import ComfyClient, _find_loras
from ai_diffusion.backend.comfy_workflow import ComfyObjectInfo
from ai_diffusion.backend.resources import ControlMode, ResourceKind, UpscalerName, resource_id
from ai_diffusion.files import FileCollection, FileLibrary
from ai_diffusion.image import Bounds, Extent, Image, Mask
from ai_diffusion.settings import PerformanceSettings
from ai_diffusion.style import Arch, Style

arch = Arch.ideogram46
checkpoint = "ideogram_4.6_int8_convrot.safetensors"
text_encoder = "qwen3vl_8b_int8_convrot.safetensors"
magic_lora = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"


def test_arch_from_string():
    assert Arch.from_string("unknown", filename=checkpoint) is arch
    assert Arch.from_string("ideogram4", filename="diffusion_models/Ideogram_4.6_bf16.gguf") is arch
    # Ideogram 4.0 needs a different workflow
    assert Arch.from_string("unknown", filename="ideogram4_int8_convrot.safetensors") is None
    assert Arch.from_string("ideogram4", filename="ideogram4_fp8_scaled.safetensors") is None
    assert arch.supports_edit and not arch.is_edit


def client_models(with_lora=True, nodes: list[str] | None = None):
    models = ClientModels()
    models.checkpoints = {
        checkpoint: CheckpointInfo(checkpoint, arch, workflow.FileFormat.diffusion)
    }
    nodes = arch.comfy_nodes if nodes is None else nodes
    info: dict[str, dict] = {n: {"input": {"required": {}}} for n in nodes}
    info["CLIPLoader"] = {"input": {"required": {"type": [["ideogram4", "flux2"]]}}}
    models.node_inputs = ComfyObjectInfo(info)
    models.resources[resource_id(ResourceKind.text_encoder, Arch.all, "qwen_3vl_8b")] = text_encoder
    models.resources[resource_id(ResourceKind.vae, arch, "default")] = "flux2-vae.safetensors"
    if with_lora:
        models.resources.update(_find_loras([magic_lora]))
    for upscaler in UpscalerName:
        models.resources[resource_id(ResourceKind.upscaler, Arch.all, upscaler)] = upscaler.value
    return models


def test_workload():
    def missing(models: ClientModels):
        client = SimpleNamespace(models=models)
        result = ComfyClient._check_workload(client, arch)  # type: ignore
        return {m.identifier for m in result if m.arch is arch}

    assert missing(client_models()) == set()
    assert missing(client_models(with_lora=False)) == set()  # optional
    # ComfyUI 0.47 only knows Ideogram 4.0
    old = client_models(nodes=["Ideogram4Scheduler"])
    assert missing(old) == {"Ideogram46MagicPrompt", "Ideogram46Snapback"}


def create(
    kind: WorkflowKind,
    canvas: Image | Extent,
    cond: ConditioningInput,
    models: ClientModels | None = None,
    mask: Mask | None = None,
    strength=1.0,
    is_live=False,
    **style_settings,
):
    models = models or client_models()
    style = Style(Path("default.json"))
    style.checkpoints = [checkpoint]
    style.sampler = style.live_sampler = "Ideogram 4.6 - 12 steps"
    style.sampler_steps = style.live_sampler_steps = 12
    style.cfg_scale = style.live_cfg_scale = 1.0
    for name, value in style_settings.items():
        setattr(style, name, value)
    files = FileLibrary(FileCollection(), FileCollection())
    inpaint = None
    if mask is not None:
        mode = workflow.InpaintMode.fill
        inpaint = workflow.detect_inpaint(mode, mask.bounds, arch, cond, strength)
    job = workflow.prepare(
        kind,
        canvas,
        cond,
        style,
        7,
        models,
        files,
        PerformanceSettings(),
        mask=mask,
        strength=strength,
        inpaint=inpaint,
        is_live=is_live,
    )
    return dict(workflow.create(job, models).root.items())


def find(nodes: dict, class_type: str):
    return [n["inputs"] for n in nodes.values() if n["class_type"] == class_type]


def source(nodes: dict, link: list):
    return nodes[str(link[0])]


def test_generate():
    nodes = create(WorkflowKind.generate, Extent(1024, 1536), ConditioningInput("a poster"))
    assert find(nodes, "CLIPLoader")[0] == {"clip_name": text_encoder, "type": "ideogram4"}
    latent = find(nodes, "EmptyFlux2LatentImage")[0]
    assert (latent["width"], latent["height"]) == (1024, 1536)

    sigmas = find(nodes, "Ideogram4Scheduler")[0]
    assert (sigmas["steps"], sigmas["width"], sigmas["height"]) == (12, 1024, 1536)
    assert (sigmas["mu"], sigmas["std"], sigmas["alpha"]) == (1.25, 2.25, 0.25)
    assert len(find(nodes, "BasicGuider")) == 1 and len(find(nodes, "CFGGuider")) == 0

    # The LoRA is only for writing the caption, not for encoding it or for the diffusion model
    magic = find(nodes, "Ideogram46MagicPrompt")
    assert len(magic) == 1
    assert magic[0]["prompt"] == "a poster"
    assert (magic[0]["width"], magic[0]["height"]) == (1024, 1536)
    lora = source(nodes, magic[0]["clip"])
    assert lora["class_type"] == "LoraLoader" and lora["inputs"]["lora_name"] == magic_lora
    assert lora["inputs"]["strength_model"] == 0 and lora["inputs"]["strength_clip"] == 1
    encode = find(nodes, "CLIPTextEncode")[0]
    assert source(nodes, encode["text"])["class_type"] == "Ideogram46MagicPrompt"
    assert source(nodes, encode["clip"])["class_type"] == "CLIPLoader"
    assert source(nodes, find(nodes, "BasicGuider")[0]["model"])["class_type"] == "UNETLoader"
    assert len(find(nodes, "ReferenceLatent")) == 0 and len(find(nodes, "Ideogram46Snapback")) == 0


caption = json.dumps({"high_level_description": "a cat", "elements": []})


@pytest.mark.parametrize("case", ["no_lora", "off", "live", "empty", "json"])
def test_prompt_used_as_is(case: str):
    prompt = {"empty": "", "json": caption}.get(case, "a cat")
    cond = ConditioningInput(prompt, style="" if case == "empty" else "photo")
    nodes = create(
        WorkflowKind.generate,
        Extent(1024, 1024),
        cond,
        client_models(with_lora=case != "no_lora"),
        is_live=case == "live",
        prompt_upsampler=case != "off",
    )
    assert len(find(nodes, "Ideogram46MagicPrompt")) == 0
    expected = {"empty": "", "json": caption}.get(case, "a cat, photo")
    assert find(nodes, "CLIPTextEncode")[0]["text"] == expected


def test_two_passes_share_caption():
    nodes = create(WorkflowKind.generate, Extent(4096, 4096), ConditioningInput("a poster"))
    assert len(find(nodes, "SamplerCustomAdvanced")) == 2
    assert len(find(nodes, "Ideogram46MagicPrompt")) == 1


def test_edit():
    reference = ControlInput(ControlMode.reference, Image.create(Extent(900, 600)))
    cond = ConditioningInput("put the hat of image 2 on the cat", control=[reference])
    cond.edit_reference = True
    nodes = create(WorkflowKind.refine, Image.create(Extent(1000, 1100)), cond)

    magic = find(nodes, "Ideogram46MagicPrompt")[0]
    assert "images.image1" in magic and "images.image2" in magic and "images.image3" not in magic
    assert "width" not in magic
    latents = find(nodes, "ReferenceLatent")
    assert len(latents) == 4  # canvas + reference, for positive and negative
    # references on the 32 pixel grid
    assert all(n["resolution_steps"] == 32 for n in find(nodes, "ImageScaleToTotalPixels"))

    snapback = find(nodes, "Ideogram46Snapback")
    assert len(snapback) == 1
    assert source(nodes, snapback[0]["image"])["class_type"] == "VAEDecode"
    assert snapback[0]["reference"] == magic["images.image1"]  # the canvas, not the reference


def test_refine_strength():
    cond = ConditioningInput("a cat")
    nodes = create(WorkflowKind.refine, Image.create(Extent(1024, 1024)), cond, strength=0.5)
    assert find(nodes, "SplitSigmas")[0]["step"] == 6
    assert len(find(nodes, "ReferenceLatent")) == 0 and len(find(nodes, "Ideogram46Snapback")) == 0


@pytest.mark.parametrize("kind", [WorkflowKind.inpaint, WorkflowKind.refine_region])
@pytest.mark.parametrize("edit", [False, True])
def test_selection(kind: WorkflowKind, edit: bool):
    cond = ConditioningInput("a red hat")
    cond.edit_reference = edit
    mask = Mask.rectangle(Bounds(256, 256, 512, 512), Bounds(256, 256, 512, 512))
    image = Image.create(Extent(1024, 1024))
    nodes = create(kind, image, cond, mask=mask)
    assert len(find(nodes, "SetLatentNoiseMask")) == 1
    assert len(find(nodes, "ReferenceLatent")) == (2 if edit else 0)
    assert ("images.image1" in find(nodes, "Ideogram46MagicPrompt")[0]) == edit


def test_large_selection_edit_is_single_pass():
    cond = ConditioningInput("make it night")
    cond.edit_reference = True
    extent = Extent(3072, 3072)
    mask = Mask.rectangle(Bounds(0, 0, 3072, 3072), Bounds(0, 0, 3072, 3072))
    nodes = create(WorkflowKind.refine_region, Image.create(extent), cond, mask=mask)
    assert len(find(nodes, "SamplerCustomAdvanced")) == 1


def test_instructions():
    control = ControlInput(ControlMode.pose, Image.create(Extent(64, 64)))
    cond = ConditioningInput("a dancer", control=[control])
    text = workflow.build_instructions(cond, arch, None)
    assert text == "Match the pose in image 1.\n\na dancer"
    assert control.mode is ControlMode.reference
