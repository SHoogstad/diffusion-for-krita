"""LoRAs which are only used for some of the sampling steps: sampling is split into stages."""

from pathlib import Path

import pytest

from ai_diffusion.backend import workflow
from ai_diffusion.backend.api import (
    ConditioningInput,
    LoraInput,
    RegionInput,
    UpscaleInput,
    WorkflowInput,
    WorkflowKind,
)
from ai_diffusion.backend.client import CheckpointInfo, ClientModels
from ai_diffusion.backend.comfy_workflow import ComfyWorkflow, Output
from ai_diffusion.backend.resources import ResourceKind, UpscalerName, resource_id
from ai_diffusion.files import File, FileCollection, FileLibrary
from ai_diffusion.image import Bounds, Extent, Image, Mask
from ai_diffusion.settings import PerformanceSettings
from ai_diffusion.style import Arch, Style

checkpoint = "zimage.safetensors"


def client_models():
    models = ClientModels()
    models.checkpoints = {
        checkpoint: CheckpointInfo(checkpoint, Arch.zimage, workflow.FileFormat.diffusion)
    }
    models.loras = ["pose.safetensors", "light.safetensors", "detail.safetensors"]
    for te in Arch.zimage.text_encoders:
        models.resources[resource_id(ResourceKind.text_encoder, Arch.all, te)] = te
    models.resources[resource_id(ResourceKind.vae, Arch.zimage, "default")] = "vae"
    for upscaler in UpscalerName:
        models.resources[resource_id(ResourceKind.upscaler, Arch.all, upscaler)] = upscaler.value
    return models


def create(
    kind: WorkflowKind,
    image: Image | Extent,
    prompt: str,
    style_loras: list[dict] | None = None,
    strength=1.0,
    mask: Mask | None = None,
    regions: list[RegionInput] | None = None,
    batch=1,
    **style_settings,
):
    models = client_models()
    style = Style(Path("default.json"))
    style.checkpoints = [checkpoint]
    style.sampler_steps = 8
    style.cfg_scale = 1.0
    style.loras = style_loras or []
    for name, value in style_settings.items():
        setattr(style, name, value)
    files = FileLibrary(FileCollection(), FileCollection())
    for lora in models.loras:
        files.loras.add(File.remote(lora))
    cond, loras, _ = workflow.prepare_prompts(
        ConditioningInput(prompt, regions=regions or []), style, 7, Arch.zimage, files=files
    )
    inpaint = None
    if mask is not None:
        mode = workflow.InpaintMode.fill
        inpaint = workflow.detect_inpaint(mode, mask.bounds, Arch.zimage, cond, strength)
        inpaint.grow, inpaint.feather = 16, 32
    perf = PerformanceSettings()
    input = workflow.prepare(
        kind,
        image,
        cond,
        style,
        7,
        models,
        files,
        perf,
        mask=mask,
        strength=strength,
        loras=loras,
        inpaint=inpaint,
        upscale_factor=2.0,
        upscale=UpscaleInput("", 32) if kind is WorkflowKind.upscale_tiled else None,
    )
    input.batch_count = batch
    assert WorkflowInput.from_dict(input.to_dict()).models == input.models
    return workflow.create(input, models)


def chain(w: ComfyWorkflow, output, key: str, type: str):
    """All nodes of a type when following the input `key` from the output."""
    result = []
    while isinstance(output, Output):
        node = w.node(output.node)
        if node.type == type:
            result.append(node)
        output = node.input(key)
    return result


def lora_names(w: ComfyWorkflow, model):
    loras = [n.input("lora_name", "") for n in chain(w, model, "model", "LoraLoader")]
    return sorted(name.removesuffix(".safetensors") for name in loras)


def stages(w: ComfyWorkflow):
    """(sampler type, LoRAs of the model) for each sampler, in the order they run."""
    result = []
    for node in w:
        if node.type == "SamplerCustomAdvanced":
            guider = w.node(node.inputs["guider"].node)  # type: ignore
            result.append((node, lora_names(w, guider.input("model"))))
        elif node.type == "SamplerCustom":
            result.append((node, lora_names(w, node.input("model"))))
    return result


def split_steps(w: ComfyWorkflow):
    return [n.input("step", 0) for n in w.find("SplitSigmas")]


def test_no_stop_is_a_single_stage():
    w = create(WorkflowKind.generate, Extent(1024, 1024), "a cat <lora:pose:0.8>")
    [(node, loras)] = stages(w)
    assert node.type == "SamplerCustomAdvanced" and loras == ["pose"]
    assert split_steps(w) == [] and len(list(w.find("LoraLoader"))) == 1


def test_generate():
    prompt = "a cat <lora:pose:0.8:stop=2>"
    w = create(
        WorkflowKind.generate,
        Extent(1024, 1024),
        prompt,
        [{"name": "light.safetensors", "strength": 1.0}],
    )
    (first, first_loras), (second, second_loras) = stages(w)
    assert first_loras == ["light", "pose"] and second_loras == ["light"]
    assert split_steps(w) == [2]
    split = next(w.find("SplitSigmas"))
    assert first.input("sigmas") == split.output(0) and second.input("sigmas") == split.output(1)
    # continues with the noisy latent, without adding noise
    assert second.type == "SamplerCustom" and second.input("add_noise", True) is False
    assert second.input("latent_image") == first.output(0)
    assert second.input("positive") == second.input("negative") and second.input(
        "cfg", 0.0
    ) == pytest.approx(1.0)
    assert next(w.find("VAEDecode")).input("samples") == second.output(1)
    # the prompt is encoded once, with both LoRAs
    assert len(list(w.find("CLIPTextEncode"))) == 1
    text = next(w.find("CLIPTextEncode"))
    assert len(chain(w, text.input("clip"), "clip", "LoraLoader")) == 2
    assert w.sample_count == 8


def test_several_stops():
    prompt = "a cat <lora:pose:stop=2> <lora:light:stop=5> <lora:detail>"
    w = create(WorkflowKind.generate, Extent(1024, 1024), prompt, cfg_scale=4.0)
    assert [l for _, l in stages(w)] == [
        ["detail", "light", "pose"],
        ["detail", "light"],
        ["detail"],
    ]
    assert split_steps(w) == [2, 3]
    _, second, third = [n for n, _ in stages(w)]
    assert third.input("latent_image") == second.output(0)
    assert third.input("cfg", 0.0) == pytest.approx(4.0)
    assert third.input("positive") != third.input("negative")


def test_start():
    prompt = "a cat <lora:pose:0.8:start=3> <lora:light>"
    w = create(WorkflowKind.generate, Extent(1024, 1024), prompt)
    (first, first_loras), (second, second_loras) = stages(w)
    assert first_loras == ["light"] and second_loras == ["light", "pose"]
    assert split_steps(w) == [2]  # steps 1 and 2 don't use it
    assert first.type == "SamplerCustomAdvanced" and second.type == "SamplerCustom"
    assert second.input("latent_image") == first.output(0)
    assert w.sample_count == 8


def test_start_and_stop():
    style_loras = [{"name": "light.safetensors", "strength": 1.0, "start_step": 4}]
    prompt = "a cat <lora:pose:start=2:stop=5>"
    w = create(WorkflowKind.generate, Extent(1024, 1024), prompt, style_loras)
    assert [l for _, l in stages(w)] == [[], ["pose"], ["light", "pose"], ["light"]]
    assert split_steps(w) == [1, 2, 2]


def test_switch_loras():
    prompt = "a cat <lora:pose:stop=3> <lora:light:start=4>"
    w = create(WorkflowKind.generate, Extent(1024, 1024), prompt)
    assert [l for _, l in stages(w)] == [["pose"], ["light"]]
    assert split_steps(w) == [3]


@pytest.mark.parametrize(
    "start, expected",
    [
        (1, [["pose"]]),
        (5, [["pose"]]),
        (6, [[], ["pose"]]),
        (8, [[], ["pose"]]),
        (9, [[]]),
    ],
)
def test_start_strength(start: int, expected):
    # At 50% strength the first step which runs is step 5
    prompt = f"a cat <lora:pose:start={start}>"
    w = create(WorkflowKind.refine, Image.create(Extent(1024, 1024)), prompt, strength=0.5)
    assert [l for _, l in stages(w)] == expected


@pytest.mark.parametrize(
    "stop, expected",
    [
        (3, [["light"]]),
        (4, [["light"]]),
        (6, None),
        (8, [["light", "pose"]]),
        (30, [["light", "pose"]]),
    ],
)
def test_strength(stop: int, expected):
    # At 50% strength steps 0 to 4 are skipped: the LoRA is not used at all if it stops before
    prompt = f"a cat <lora:pose:stop={stop}> <lora:light>"
    w = create(WorkflowKind.refine, Image.create(Extent(1024, 1024)), prompt, strength=0.5)
    if expected is None:
        assert [l for _, l in stages(w)] == [["light", "pose"], ["light"]]
        assert split_steps(w) == [4, 2]
    else:
        assert [l for _, l in stages(w)] == expected
        assert split_steps(w) == [4]


def test_minimum_steps():
    # Low strength increases the total steps, the LoRA is removed at the same noise level
    sampling = workflow.SamplingInput("euler", "simple", 1.0, total_steps=16, start_step=12)
    loras = [LoraInput("a", 1.0, stop_step=7), LoraInput("b", 1.0)]
    scaled = workflow._scale_lora_steps(loras, sampling, 8)
    assert [l.stop_step for l in scaled] == [14, 0] and loras[0].stop_step == 7
    assert [l.start_step for l in scaled] == [1, 1]
    [scaled] = workflow._scale_lora_steps([LoraInput("a", 1.0, start_step=7)], sampling, 8)
    assert scaled.steps is not None and scaled.steps.start == 12  # 6 of 8 steps without it


@pytest.mark.parametrize("kind", [WorkflowKind.inpaint, WorkflowKind.refine_region])
def test_mask(kind: WorkflowKind):
    image = Image.create(Extent(1024, 1024))
    mask = Mask.rectangle(Bounds(64, 64, 384, 384), Bounds(256, 256, 512, 512))
    strength = 1.0 if kind is WorkflowKind.inpaint else 0.5
    stop = 2 if kind is WorkflowKind.inpaint else 5
    w = create(kind, image, f"a cat <lora:pose:stop={stop}>", strength=strength, mask=mask)
    first, second = [n for n, _ in stages(w)][:2]
    assert [l for _, l in stages(w)][:2] == [["pose"], []]
    # The area around the mask must stay the original image without noise: each stage adds it anew
    assert first.type == second.type == "SamplerCustomAdvanced"
    assert first.input("noise") == second.input("noise")
    first_latent = w.node(first.inputs["latent_image"].node)  # type: ignore
    second_latent = w.node(second.inputs["latent_image"].node)  # type: ignore
    assert first_latent.type == second_latent.type == "SetLatentNoiseMask"
    assert second_latent.input("samples") == first.output(1)
    # Soft mask values are split at the threshold differential diffusion has at the stop step
    masks = [w.node(n.inputs["mask"].node) for n in (first_latent, second_latent)]  # type: ignore
    assert all(m.type == "INPAINT_DenoiseToCompositingMask" for m in masks)
    assert masks[0].input("mask") == masks[1].input("mask")
    assert masks[0].input("offset", 0.0) == pytest.approx(0.75)
    assert masks[0].input("threshold", 0.0) == pytest.approx(0.999)
    assert masks[1].input("offset", 1.0) == pytest.approx(0.0)
    assert masks[1].input("threshold", 0.0) == pytest.approx(0.749)
    # Differential diffusion stays in the model without the LoRA
    guider = w.node(second.inputs["guider"].node)  # type: ignore
    assert len(chain(w, guider.input("model"), "model", "DifferentialDiffusion")) == 1


def test_region_lora():
    extent = Extent(1024, 1024)
    bounds = Bounds(0, 0, 1024, 1024)
    regions = [
        RegionInput(Image.create(extent), bounds, "a forest"),
        RegionInput(Image.create(extent), bounds, "a cat <lora:pose:stop=3> <lora:light>"),
    ]
    w = create(WorkflowKind.generate, extent, "", regions=regions, cfg_scale=4.0)
    first, second = [n for n, _ in stages(w)]
    guider = w.node(first.inputs["guider"].node)  # type: ignore

    def hooks(output: Output):
        found = w._dependencies(output)
        loras = [w.node(id) for id in sorted(found) if w.node(id).type == "CreateHookLora"]
        return [n.input("lora_name", "") for n in loras]

    for cond in ("positive", "negative"):
        assert hooks(guider.inputs[cond]) == ["pose.safetensors", "light.safetensors"]  # type: ignore
        assert hooks(second.inputs[cond]) == ["light.safetensors"]  # type: ignore

    # without other LoRAs the region prompt doesn't use hooks at all after the stop
    regions[1].positive = "a cat <lora:pose:stop=3>"
    w = create(WorkflowKind.generate, extent, "", regions=regions, cfg_scale=4.0)
    second = stages(w)[1][0]
    assert hooks(second.inputs["positive"]) == []  # type: ignore
    types = {w.node(id).type for id in w._dependencies(second.inputs["positive"])}  # type: ignore
    assert "SetClipHooks" not in types and "CLIPTextEncode" in types


def test_region_lora_start():
    extent = Extent(1024, 1024)
    bounds = Bounds(0, 0, 1024, 1024)
    regions = [
        RegionInput(Image.create(extent), bounds, "a forest"),
        RegionInput(Image.create(extent), bounds, "a cat <lora:pose:start=4>"),
    ]
    w = create(WorkflowKind.generate, extent, "", regions=regions, cfg_scale=4.0)
    first, second = [n for n, _ in stages(w)]
    guider = w.node(first.inputs["guider"].node)  # type: ignore

    def has_hooks(output):
        return "CreateHookLora" in {w.node(id).type for id in w._dependencies(output)}

    assert not has_hooks(guider.inputs["positive"]) and has_hooks(second.inputs["positive"])


def test_tiles_share_the_model():
    image = Image.create(Extent(1024, 1024))
    prompt = "a cat <lora:pose:stop=6> <lora:light>"
    w = create(WorkflowKind.upscale_tiled, image, prompt, strength=0.5)
    tiles = len(list(w.find("VAEDecode")))
    assert tiles > 1 and len(stages(w)) == 2 * tiles
    # pose + light, and light alone
    assert len(list(w.find("LoraLoader"))) == 3


def test_metadata():
    assert LoraInput("a", 0.5).to_metadata() == {"name": "a", "weight": 0.5}
    lora = LoraInput.from_dict({"name": "a", "strength": 0.5, "stop_step": 4, "enabled": True})
    assert lora.to_metadata() == {"name": "a", "weight": 0.5, "stop_step": 4}
    lora = LoraInput.from_dict({"name": "a", "strength": 0.5, "start_step": 3})
    assert lora.to_metadata() == {"name": "a", "weight": 0.5, "start_step": 3}
