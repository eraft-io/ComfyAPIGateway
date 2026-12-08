"""Compile the MiniMax H3 workflow and compare against the captured API request."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.workflow import (
    BindingError,
    CompiledWorkflow,
    aspect_ratio_options,
)

# Nodes whose literal default differs between the template and the captured run.
VALUE_DIFF_NODES = {"140:131": {"prompt"}, "140:133": {"value"}}

EXPECTED_BINDINGS = {
    "prompt": ("140:131", "prompt"),
    "width": ("140:131", "width"),
    "height": ("140:131", "height"),
    "duration": ("140:133", "value"),
    "seed": ("140:129", "noise_seed"),
    "turbo_mode": ("140:139", "value"),
    "turbo_steps": ("140:138", "value"),
    "base_steps": ("140:137", "value"),
    "filename_prefix": ("92", "filename_prefix"),
    "fps": ("140:130", "fps"),
    "aspect_ratio": ("115", "aspect_ratio"),
    "megapixels": ("115", "megapixels"),
}


@pytest.fixture(scope="module")
def compiled(workflow_json, object_info) -> CompiledWorkflow:
    return CompiledWorkflow(workflow_json, object_info, "test")


def test_node_count_and_pruning(compiled, reference):
    # the disconnected edge-preserving-blur subgraph (145:*) must be pruned
    assert len(compiled.prompt) == 23
    assert not any(nid.startswith("145:") for nid in compiled.prompt)
    assert set(compiled.prompt) == set(reference["prompt"]) - {
        "145:141", "145:142", "145:143", "145:144"
    }


def test_no_unsupported_classes(compiled):
    assert compiled.unsupported_classes == []


def test_bindings(compiled):
    assert compiled.bindings == EXPECTED_BINDINGS


def test_inputs_match_reference(compiled, reference):
    for node_id, node in compiled.prompt.items():
        ref_inputs = reference["prompt"][node_id]["inputs"]
        assert node["class_type"] == reference["prompt"][node_id]["class_type"]
        skip = VALUE_DIFF_NODES.get(node_id, set())
        for name, value in node["inputs"].items():
            if name in skip:
                continue
            assert value == ref_inputs[name], f"{node_id}.{name}: {value!r} != {ref_inputs[name]!r}"
        assert set(node["inputs"]) == set(ref_inputs), node_id


def test_build_applies_params(compiled):
    params = {
        "prompt": "a cat",
        "duration": 8,
        "seed": 42,
        "turbo_mode": True,
        "fps": 30,
        "aspect_ratio": "16:9 (Widescreen)",
        "megapixels": 0.4,
    }
    prompt, applied = compiled.build(params)
    assert applied == params
    assert prompt["140:131"]["inputs"]["prompt"] == "a cat"
    assert prompt["140:133"]["inputs"]["value"] == 8
    assert prompt["140:129"]["inputs"]["noise_seed"] == 42
    assert prompt["140:139"]["inputs"]["value"] is True
    assert prompt["140:130"]["inputs"]["fps"] == 30
    assert prompt["115"]["inputs"]["megapixels"] == 0.4
    # original compiled prompt is untouched (deep copy)
    assert compiled.prompt["140:131"]["inputs"]["prompt"] != "a cat"


def test_build_rejects_unknown_field(compiled):
    with pytest.raises(BindingError):
        compiled.build({"not_a_field": 1})


def test_build_skips_none(compiled):
    prompt, applied = compiled.build({"prompt": None, "seed": 7})
    assert applied == {"seed": 7}


def test_aspect_ratio_options(object_info):
    options = aspect_ratio_options(object_info)
    assert "16:9 (Widescreen)" in options
    assert len(options) == 8


def test_describe(compiled):
    info = compiled.describe(["16:9 (Widescreen)"])
    assert info["node_count"] == 23
    assert info["options"]["aspect_ratio"] == ["16:9 (Widescreen)"]
    assert "prompt" in info["inputs"]
    assert info["digest"]


# -- i2v (image-to-video) workflow ------------------------------------------
I2V_WORKFLOW = (
    Path(__file__).resolve().parent.parent
    / "workflows"
    / "video_minimax_h3_i2v_image_to_vedio.json"
)


@pytest.fixture(scope="module")
def i2v_compiled(object_info) -> CompiledWorkflow:
    workflow = json.loads(I2V_WORKFLOW.read_text("utf-8"))
    return CompiledWorkflow(workflow, object_info, "test:i2v")


def test_i2v_compiles(i2v_compiled):
    assert len(i2v_compiled.prompt) == 24
    assert i2v_compiled.unsupported_classes == []
    assert i2v_compiled.prompt["92"]["class_type"] == "SaveVideo"


def test_i2v_image_binding(i2v_compiled):
    assert i2v_compiled.bindings["image"] == ("114", "image")
    assert i2v_compiled.prompt["114"]["class_type"] == "LoadImage"
    assert i2v_compiled.bindings["prompt"][0] == "105:104"


def test_i2v_build_applies_image(i2v_compiled):
    prompt, applied = i2v_compiled.build({"image": "ref.png", "prompt": "a cat"})
    assert prompt["114"]["inputs"]["image"] == "ref.png"
    assert applied["image"] == "ref.png"
    assert applied["prompt"] == "a cat"


def test_t2v_has_no_image_binding(compiled):
    assert "image" not in compiled.bindings
    with pytest.raises(BindingError):
        compiled.build({"image": "ref.png"})