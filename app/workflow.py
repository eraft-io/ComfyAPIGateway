"""Compile a ComfyUI UI workflow (including subgraphs) into an API prompt.

The gateway never asks operators to hand-craft API prompts: it loads the same
workflow the web UI uses, flattens subgraphs (``"140:131"`` style node ids),
maps widget values onto inputs and discovers the user-facing knobs
(prompt / duration / seed / resolution / turbo switch / fps / filename prefix).
"""

from __future__ import annotations

import hashlib
import json
import logging
from copy import deepcopy
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)

NOTE_TYPES = {"MarkdownNote", "Note"}
PASSTHROUGH_TYPES = {"Reroute"}
PRIMITIVE_NODE_TYPE = "PrimitiveNode"
SKIPPED_WIDGET_NAMES = {"control_after_generate"}
CONTROL_LIKE_VALUES = {"fixed", "increment", "decrement", "randomize"}


class WorkflowError(Exception):
    """Raised when the workflow cannot be compiled or a binding cannot be applied."""


class BindingError(WorkflowError):
    """Raised when a requested input is not exposed by the workflow."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _normalize_link(raw: Any) -> dict[str, int] | None:
    if isinstance(raw, dict):
        try:
            return {
                "id": int(raw["id"]),
                "origin_id": int(raw["origin_id"]),
                "origin_slot": int(raw["origin_slot"]),
                "target_id": int(raw["target_id"]),
                "target_slot": int(raw["target_slot"]),
            }
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(raw, (list, tuple)) and len(raw) >= 5:
        try:
            return {
                "id": int(raw[0]),
                "origin_id": int(raw[1]),
                "origin_slot": int(raw[2]),
                "target_id": int(raw[3]),
                "target_slot": int(raw[4]),
            }
        except (TypeError, ValueError):
            return None
    return None


def _widget_values(node: dict) -> dict[str, Any]:
    """Return widget values keyed by input name.

    Newer frontends serialize ``widgets_values_named``; older ones only expose a
    positional ``widgets_values`` array, which we pair with widget inputs in
    declaration order (skipping seed-control pseudo values).
    """
    named = node.get("widgets_values_named")
    if isinstance(named, dict):
        return dict(named)
    raw = node.get("widgets_values")
    if isinstance(raw, dict):
        return dict(raw)
    values: dict[str, Any] = {}
    if not isinstance(raw, list):
        return values
    widget_inputs = [inp for inp in node.get("inputs") or [] if inp.get("widget")]
    index = 0
    for inp in widget_inputs:
        name = inp.get("name")
        if name is None:
            continue
        if index >= len(raw):
            break
        value = raw[index]
        values[name] = value
        index += 1
        # seed inputs are followed by an extra control_after_generate string
        if (
            index < len(raw)
            and isinstance(raw[index], str)
            and raw[index] in CONTROL_LIKE_VALUES
        ):
            index += 1
    return values


def _is_ref(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
    )


# --------------------------------------------------------------------------- #
# Graph scopes
# --------------------------------------------------------------------------- #
class _Scope:
    """One graph level (top level graph or an expanded subgraph instance)."""

    __slots__ = ("graph", "prefix", "subgraphs", "boundary", "links", "nodes", "output_links")

    def __init__(
        self,
        graph: dict,
        prefix: str,
        subgraphs: dict[str, dict],
        boundary: dict[int, tuple[str, Any] | tuple[str, str, int] | None],
    ) -> None:
        self.graph = graph
        self.prefix = prefix
        self.subgraphs = subgraphs
        self.boundary = boundary
        self.links: dict[int, dict] = {}
        for raw in graph.get("links") or []:
            link = _normalize_link(raw)
            if link:
                self.links[link["id"]] = link
        self.nodes: dict[int, dict] = {}
        for node in graph.get("nodes") or []:
            try:
                self.nodes[int(node["id"])] = node
            except (KeyError, TypeError, ValueError):
                continue
        self.output_links: dict[int, dict] = {}
        for link in self.links.values():
            if link["target_id"] == -20:
                self.output_links[link["target_slot"]] = link


Source = tuple[str, Any] | None  # ("node", id, slot) | ("value", v)


def _expand_instance(parent: _Scope, node: dict) -> _Scope:
    subgraph = parent.subgraphs.get(str(node.get("type")))
    if subgraph is None:
        raise WorkflowError(f"missing subgraph definition for node {node.get('id')}")
    prefix = f"{parent.prefix}{node.get('id')}:"
    instance_inputs = node.get("inputs") or []
    named = _widget_values(node)
    boundary: dict[int, Source] = {}
    for index, sub_input in enumerate(subgraph.get("inputs") or []):
        name = sub_input.get("name")
        target = None
        for candidate in instance_inputs:
            if candidate.get("name") == name:
                target = candidate
                break
        if target is None and index < len(instance_inputs):
            target = instance_inputs[index]
        if target is not None and target.get("link") is not None:
            boundary[index] = _resolve(parent, target["link"])
        elif name in named:
            boundary[index] = ("value", named[name])
        elif target is not None and target.get("name") in named:
            boundary[index] = ("value", named[target["name"]])
        else:
            boundary[index] = None
    return _Scope(subgraph, prefix, parent.subgraphs, boundary)


def _resolve(scope: _Scope, link_id: int, depth: int = 0) -> Source:
    if depth > 64:
        raise WorkflowError("link resolution exceeded max depth (cycle?)")
    link = scope.links.get(link_id)
    if link is None:
        return None
    origin = link["origin_id"]
    if origin == -10:
        return scope.boundary.get(link["origin_slot"])
    node = scope.nodes.get(origin)
    if node is None:
        return None
    node_type = str(node.get("type"))
    mode = int(node.get("mode", 0) or 0)
    if node_type in scope.subgraphs:
        if mode != 0:
            return None
        sub_scope = _expand_instance(scope, node)
        inner = sub_scope.output_links.get(link["origin_slot"])
        if inner is None:
            return None
        return _resolve(sub_scope, inner["id"], depth + 1)
    if node_type in PASSTHROUGH_TYPES:
        for candidate in node.get("inputs") or []:
            if candidate.get("link") is not None:
                return _resolve(scope, candidate["link"], depth + 1)
        return None
    if node_type == PRIMITIVE_NODE_TYPE:
        values = _widget_values(node)
        if values:
            return ("value", next(iter(values.values())))
        return None
    if mode != 0:
        return None
    return ("node", f"{scope.prefix}{origin}", link["origin_slot"])


def _collect_nodes(scope: _Scope, prompt: dict[str, dict], depth: int = 0) -> None:
    if depth > 32:
        raise WorkflowError("subgraph nesting too deep")
    for node in scope.graph.get("nodes") or []:
        node_type = str(node.get("type"))
        if node_type in scope.subgraphs:
            if int(node.get("mode", 0) or 0) != 0:
                continue
            _collect_nodes(_expand_instance(scope, node), prompt, depth + 1)
            continue
        if node_type in NOTE_TYPES or node_type in PASSTHROUGH_TYPES or node_type == PRIMITIVE_NODE_TYPE:
            continue
        if int(node.get("mode", 0) or 0) != 0:
            continue
        node_id = f"{scope.prefix}{node.get('id')}"
        inputs: dict[str, Any] = {}
        for candidate in node.get("inputs") or []:
            name = candidate.get("name")
            if not name or candidate.get("link") is None:
                continue
            source = _resolve(scope, candidate["link"])
            if source is None:
                continue
            if source[0] == "node":
                inputs[name] = [source[1], source[2]]
            else:
                inputs[name] = source[1]
        for name, value in _widget_values(node).items():
            if name in inputs or name in SKIPPED_WIDGET_NAMES or name.endswith(".control_after_generate"):
                continue
            inputs[name] = value
        prompt[node_id] = {"class_type": node_type, "inputs": inputs}


# --------------------------------------------------------------------------- #
# Prompt pruning / bindings
# --------------------------------------------------------------------------- #
def _prune(prompt: dict[str, dict], object_info: dict) -> dict[str, dict]:
    terminals = [
        node_id
        for node_id, node in prompt.items()
        if (object_info.get(node["class_type"]) or {}).get("output_node")
    ]
    if not terminals:
        return prompt
    keep: set[str] = set()
    stack = list(terminals)
    while stack:
        node_id = stack.pop()
        if node_id in keep or node_id not in prompt:
            continue
        keep.add(node_id)
        for value in prompt[node_id]["inputs"].values():
            if _is_ref(value) and value[0] in prompt:
                stack.append(value[0])
    return {node_id: node for node_id, node in prompt.items() if node_id in keep}


def _scalar_target(prompt: dict[str, dict], value: Any) -> tuple[str, str] | None:
    """Resolve a possibly-referenced scalar to the node input that owns it."""
    if not _is_ref(value):
        return None
    node_id = value[0]
    node = prompt.get(node_id)
    if node is None:
        return None
    if node["class_type"].startswith("Primitive"):
        return (node_id, "value")
    for name in ("switch", "value", "noise_seed"):
        if name in node["inputs"] and not _is_ref(node["inputs"][name]):
            return (node_id, name)
    return None


def _first(prompt: dict[str, dict], predicate: Callable[[str, dict], bool]) -> str | None:
    for node_id in sorted(prompt, key=lambda item: (len(item), item)):
        if predicate(node_id, prompt[node_id]):
            return node_id
    return None


def _literal(prompt: dict[str, dict], binding: tuple[str, str] | None) -> Any:
    if not binding:
        return None
    node = prompt.get(binding[0])
    if not node:
        return None
    value = node["inputs"].get(binding[1])
    return None if _is_ref(value) else value


def _discover_bindings(prompt: dict[str, dict]) -> tuple[dict[str, tuple[str, str]], dict[str, Any]]:
    bindings: dict[str, tuple[str, str]] = {}

    def has_input(node_id: str, name: str) -> bool:
        return name in prompt[node_id]["inputs"]

    def bind(field_name: str, node_id: str | None, input_name: str) -> None:
        if node_id and has_input(node_id, input_name):
            bindings[field_name] = (node_id, input_name)

    # Generator node: consumes prompt text plus clip/vae latents.
    def generator_score(node_id: str, node: dict) -> int:
        inputs = node["inputs"]
        if "prompt" not in inputs or not isinstance(inputs.get("prompt"), str):
            return -1
        score = 0
        if "clip" in inputs:
            score += 2
        if "vae" in inputs:
            score += 2
        for key in ("width", "height", "length"):
            if key in inputs:
                score += 1
        return score

    candidates = [(generator_score(nid, node), nid) for nid, node in prompt.items()]
    candidates.sort(reverse=True)
    gen_id = candidates[0][1] if candidates and candidates[0][0] > 0 else None
    bind("prompt", gen_id, "prompt")
    if gen_id:
        bind("width", gen_id, "width")
        bind("height", gen_id, "height")
        length = prompt[gen_id]["inputs"].get("length")
        # duration -> PrimitiveFloat -> ComfyMathExpression -> length
        if _is_ref(length):
            math_node = prompt.get(length[0])
            if math_node and math_node["class_type"] == "ComfyMathExpression":
                for value in math_node["inputs"].values():
                    if not _is_ref(value):
                        continue
                    source = prompt.get(value[0])
                    if source and source["class_type"] == "PrimitiveFloat":
                        bind("duration", value[0], "value")
                        break

    bind("seed", _first(prompt, lambda _nid, node: node["class_type"] == "RandomNoise"), "noise_seed")

    # Turbo / lightning LoRA switch is wired into the guider + scheduler.
    def switch_upstream(node_id: str) -> dict | None:
        node = prompt.get(node_id)
        if not node:
            return None
        for key in ("model",):
            ref = node["inputs"].get(key)
            if _is_ref(ref):
                upstream = prompt.get(ref[0])
                if upstream and upstream["class_type"] == "ComfySwitchNode":
                    return upstream
        return None

    guider_id = _first(prompt, lambda _nid, node: node["class_type"] == "BasicGuider")
    switch = switch_upstream(guider_id) if guider_id else None
    if switch:
        switch_value = switch["inputs"].get("switch")
        if _is_ref(switch_value):
            target = _scalar_target(prompt, switch_value)
            if target:
                bindings["turbo_mode"] = target
        else:
            # find owning node id
            for nid, node in prompt.items():
                if node is switch:
                    bindings["turbo_mode"] = (nid, "switch")
                    break
        for field_name, key in (("turbo_steps", "on_true"), ("base_steps", "on_false")):
            branch = prompt_switch_input(prompt, switch, key)
            if branch:
                bindings[field_name] = branch

    scheduler_id = _first(prompt, lambda _nid, node: node["class_type"] == "BasicScheduler")
    if scheduler_id and "steps" in prompt[scheduler_id]["inputs"]:
        steps_ref = prompt[scheduler_id]["inputs"]["steps"]
        steps_switch = prompt.get(steps_ref[0]) if _is_ref(steps_ref) else None
        if steps_switch and steps_switch["class_type"] == "ComfySwitchNode" and "turbo_steps" not in bindings:
            for field_name, key in (("turbo_steps", "on_true"), ("base_steps", "on_false")):
                branch = prompt_switch_input(prompt, steps_switch, key)
                if branch:
                    bindings[field_name] = branch

    bind(
        "filename_prefix",
        _first(prompt, lambda _nid, node: node["class_type"] == "SaveVideo"),
        "filename_prefix",
    )
    bind("fps", _first(prompt, lambda _nid, node: node["class_type"] == "CreateVideo"), "fps")
    resolution_id = _first(prompt, lambda _nid, node: node["class_type"] == "ResolutionSelector")
    bind("aspect_ratio", resolution_id, "aspect_ratio")
    bind("megapixels", resolution_id, "megapixels")
    # i2v workflows feed a reference image through a LoadImage node.
    bind("image", _first(prompt, lambda _nid, node: node["class_type"] == "LoadImage"), "image")

    defaults = {field_name: _literal(prompt, binding) for field_name, binding in bindings.items()}
    return bindings, defaults


def prompt_switch_input(
    prompt: dict[str, dict], switch: dict, key: str
) -> tuple[str, str] | None:
    value = switch["inputs"].get(key)
    target = _scalar_target(prompt, value)
    return target


def _hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# --------------------------------------------------------------------------- #
# Compiled workflow
# --------------------------------------------------------------------------- #
class CompiledWorkflow:
    def __init__(self, workflow: dict, object_info: dict, source: str) -> None:
        self.source = source
        self.workflow = workflow
        self.workflow_id = str(workflow.get("id") or "")
        self.object_info = object_info
        raw_prompt: dict[str, dict] = {}
        subgraphs = {
            str(subgraph.get("id")): subgraph
            for subgraph in (workflow.get("definitions") or {}).get("subgraphs") or []
        }
        top = _Scope(workflow, "", subgraphs, {})
        _collect_nodes(top, raw_prompt)
        self.prompt = _prune(raw_prompt, object_info)
        self.bindings, self.defaults = _discover_bindings(self.prompt)
        self.unsupported_classes = sorted(
            {
                node["class_type"]
                for node in self.prompt.values()
                if node["class_type"] not in object_info
            }
        )
        self.digest = _hash({"prompt": self.prompt, "bindings": self.bindings})

    # -- public -------------------------------------------------------------
    @property
    def exposed_fields(self) -> dict[str, Any]:
        return {
            field_name: {"node": node_id, "input": input_name, "default": self.defaults.get(field_name)}
            for field_name, (node_id, input_name) in sorted(self.bindings.items())
        }

    def build(self, params: dict[str, Any]) -> tuple[dict[str, dict], dict[str, Any]]:
        prompt = deepcopy(self.prompt)
        applied: dict[str, Any] = {}
        for field_name, value in params.items():
            if value is None:
                continue
            binding = self.bindings.get(field_name)
            if binding is None:
                raise BindingError(f"workflow does not expose input '{field_name}'")
            node_id, input_name = binding
            node = prompt.get(node_id)
            if node is None or input_name not in node["inputs"]:
                raise BindingError(
                    f"binding for '{field_name}' points at missing node {node_id}.{input_name}"
                )
            node["inputs"][input_name] = value
            applied[field_name] = value
        return _prune(prompt, self.object_info), applied

    def describe(self, aspect_ratios: list[str] | None = None) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "source": self.source,
            "digest": self.digest,
            "node_count": len(self.prompt),
            "classes": sorted({node["class_type"] for node in self.prompt.values()}),
            "unsupported_classes": self.unsupported_classes,
            "inputs": self.exposed_fields,
            "options": {"aspect_ratio": aspect_ratios or []},
        }


def _combo_options(spec: Any) -> list[str]:
    """Extract combo options from either the legacy or the new object_info schema.

    Legacy: ``[[opt, ...], {...}]``. New: ``["COMBO", {"options": [opt, ...]}]``.
    """
    if not isinstance(spec, list) or not spec:
        return []
    head = spec[0]
    if isinstance(head, list):
        return [str(item) for item in head]
    if isinstance(head, str) and head.upper() == "COMBO":
        for extra in spec[1:]:
            if isinstance(extra, dict) and isinstance(extra.get("options"), list):
                return [str(item) for item in extra["options"]]
    return []


def aspect_ratio_options(object_info: dict) -> list[str]:
    spec = (object_info.get("ResolutionSelector") or {}).get("input", {}).get("required", {})
    return _combo_options(spec.get("aspect_ratio"))
