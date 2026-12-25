"""Typed, backend-neutral stage contracts and immutable finish graphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class StagePort:
    name: str
    kind: str
    required: bool = True


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    revision: int
    inputs: tuple[StagePort, ...]
    outputs: tuple[StagePort, ...] = (StagePort("image", "image"),)
    description: str = ""
    #: The name the Studio shows for the stage.
    label: str = ""


@dataclass(frozen=True)
class StageRef:
    node: str
    port: str

    def as_json(self) -> dict[str, str]:
        return {"node": self.node, "port": self.port}


@dataclass(frozen=True)
class StageNode:
    node_id: str
    stage_id: str
    revision: int = 1
    inputs: Mapping[str, StageRef] = field(default_factory=dict)

    def as_json(self) -> dict:
        return {
            "id": self.node_id, "stage": self.stage_id, "revision": self.revision,
            "inputs": {name: ref.as_json() for name, ref in self.inputs.items()},
        }


@dataclass(frozen=True)
class StageGraph:
    nodes: tuple[StageNode, ...]
    inputs: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, StageRef] = field(default_factory=dict)

    def as_json(self) -> dict:
        return {
            "inputs": dict(self.inputs),
            "nodes": [node.as_json() for node in self.nodes],
            "outputs": {name: ref.as_json() for name, ref in self.outputs.items()},
        }

    def ordered(self) -> tuple[StageNode, ...]:
        return tuple(self._ordered())

    def _ordered(self) -> list[StageNode]:
        remaining = list(self.nodes)
        ready: list[StageNode] = []
        done = set()
        while remaining:
            for index, node in enumerate(remaining):
                if all(ref.node in done or ref.node == "input" for ref in node.inputs.values()):
                    ready.append(remaining.pop(index))
                    done.add(node.node_id)
                    break
            else:
                raise ValueError("stage graph contains a cycle")
        return ready

    def validate(self, specs: Mapping[str, StageSpec] | None = None) -> None:
        specs = FINISH_SPECS if specs is None else specs
        nodes = {}
        for node in self.nodes:
            if not node.node_id or node.node_id in nodes or node.node_id == "input":
                raise ValueError(f"duplicate or invalid stage node {node.node_id!r}")
            spec = specs.get(node.stage_id)
            if spec is None:
                raise ValueError(f"unknown stage {node.stage_id!r}")
            if spec.revision != node.revision:
                raise ValueError(f"unsupported revision {node.revision} for stage {node.stage_id!r}")
            unknown = set(node.inputs) - {port.name for port in spec.inputs}
            if unknown:
                raise ValueError(f"stage {node.node_id!r} has unknown input {sorted(unknown)[0]!r}")
            for port in spec.inputs:
                if port.required and port.name not in node.inputs:
                    raise ValueError(f"stage {node.node_id!r} requires {port.name!r}")
            nodes[node.node_id] = node
        for node in self.nodes:
            spec = specs[node.stage_id]
            for name, ref in node.inputs.items():
                port = next(port for port in spec.inputs if port.name == name)
                self._validate_ref(ref, port.kind, nodes, specs)
        for name, ref in self.outputs.items():
            self._validate_ref(ref, "image", nodes, specs)
        for node in self.nodes:
            for name, ref in node.inputs.items():
                if ref.node != "input":
                    continue
                expected = next(port.kind for port in specs[node.stage_id].inputs if port.name == name)
                if self.inputs.get(ref.port) != expected:
                    raise ValueError(f"unknown or incompatible external input {ref.port!r}")
        self._ordered()

    @staticmethod
    def _validate_ref(ref: StageRef, kind: str, nodes: dict[str, StageNode], specs: Mapping[str, StageSpec]) -> None:
        if ref.node == "input":
            # External types are declared by the graph; the caller validates them below.
            if not ref.port:
                raise ValueError("stage graph input port is empty")
            return
        node = nodes.get(ref.node)
        if node is None:
            raise ValueError(f"unknown stage node {ref.node!r}")
        output = next((port for port in specs[node.stage_id].outputs if port.name == ref.port), None)
        if output is None or output.kind != kind:
            raise ValueError(f"stage {ref.node!r} output {ref.port!r} is not {kind!r}")

    def __post_init__(self) -> None:
        if any(not name or not kind for name, kind in self.inputs.items()):
            raise ValueError("stage graph input names and types are required")

def _image(stage_id: str, label: str = "", description: str = "") -> StageSpec:
    return StageSpec(stage_id, 1, (StagePort("image", "image"),), label=label, description=description)


RENDER_SPECS = {
    spec.stage_id: spec for spec in (
        StageSpec("conditioning", 1, (StagePort("text", "text"), StagePort("references", "reference", False), StagePort("mask", "mask", False)), (StagePort("conditioning", "conditioning"),)),
        StageSpec("sampling", 1, (StagePort("conditioning", "conditioning"),), (StagePort("latent", "latent"),)),
        StageSpec("decode", 1, (StagePort("latent", "latent"),)),
    )
}
#: Every backend renders through these stages (a render session's
#: ``sample_latent`` and ``decode``).
RENDER_STAGES = ("conditioning", "sampling", "decode")

PRODUCT_SPECS = {
    spec.stage_id: spec for spec in (_image("delivery"),)
}

#: The finishing stages a plan may list, with the names the Studio shows
#: and, for the model-independent ones, what they do.
FINISH_SPECS = {
    spec.stage_id: spec for spec in (
        StageSpec(
            "tiled-redraw", 1, (StagePort("image", "image"), StagePort("conditioning", "conditioning")),
            label="Tiled redraw",
        ),
        StageSpec("color-match", 1, (StagePort("source", "image"), StagePort("redraw", "image")), label="ColorMatch"),
        _image("model-upscale", "Model upscale", "Direct model upscale to the output size"),
        _image("seedvr2", "SeedVR2", "SeedVR2 neural upscaling"),
        StageSpec(
            "blend", 1, (StagePort("base", "image"), StagePort("seedvr2", "image")),
            label="Blend", description="Conventional detail blend",
        ),
        _image("cleanup", "Cleanup", "Edge-aware final cleanup"),
        _image("restoration", "Restore", "Selectable same-resolution restoration"),
        _image("tonal-balance", "Tonal balance", "Neutral final tonal balance"),
        _image("dlss5", "DLSS 5", "DLSS5NR same-resolution enhancement"),
    )
}


def render_graph(stage_ids: tuple[str, ...], roles: tuple[str, ...]) -> StageGraph:
    nodes = []
    current = None
    for stage_id in stage_ids:
        if stage_id not in RENDER_SPECS:
            raise ValueError(f"unknown render stage {stage_id!r}")
        if stage_id == "conditioning":
            refs = {"text": StageRef("input", "text")}
            if roles:
                refs["references"] = StageRef("input", "references")
        elif current is not None:
            refs = {"conditioning" if stage_id == "sampling" else "latent": current}
        else:
            raise ValueError("render stages must begin with conditioning")
        node = StageNode(stage_id, stage_id, 1, refs)
        nodes.append(node)
        current = StageRef(stage_id, RENDER_SPECS[stage_id].outputs[0].name)
    if current is None:
        raise ValueError("render stages must not be empty")
    return StageGraph(tuple(nodes), {"text": "text", "references": "reference", "mask": "mask"}, {"image": current})


def program_graph(render: StageGraph, finish: StageGraph) -> StageGraph:
    """Join render and finish without hiding their external typed ports."""
    nodes = []
    inputs = dict(render.inputs)
    render_output = render.outputs["image"]
    conditioning = next((node for node in render.nodes if node.stage_id == "conditioning"), None)
    base = StageRef(f"render:{render_output.node}", render_output.port)

    def ref_for(ref: StageRef, prefix: str) -> StageRef:
        if ref.node != "input":
            return StageRef(f"{prefix}:{ref.node}", ref.port)
        if prefix == "finish" and ref.port == "base":
            return base
        if prefix == "finish" and ref.port == "conditioning" and conditioning is not None:
            return StageRef(f"render:{conditioning.node_id}", "conditioning")
        if prefix == "finish":
            inputs[ref.port] = finish.inputs[ref.port]
        return ref

    for graph, prefix in ((render, "render"), (finish, "finish")):
        for node in graph.nodes:
            nodes.append(StageNode(f"{prefix}:{node.node_id}", node.stage_id, node.revision,
                                   {name: ref_for(ref, prefix) for name, ref in node.inputs.items()}))
    final = finish.outputs.get("final")
    nodes.append(StageNode("delivery:save", "delivery", 1, {"image": base if final is None else ref_for(final, "finish")}))
    return StageGraph(tuple(nodes), inputs, {"image": StageRef("delivery:save", "image")})


def finish_graph(stages: tuple) -> StageGraph:
    nodes = []
    current = StageRef("input", "base")
    before_redraw = current
    base = current
    seedvr2 = StageRef("seedvr2", "image")
    redraw = StageRef("tiled-redraw", "image")
    for stage in stages:
        stage_id = stage.stage_id
        node_id = f"{stage_id}-{stage.position}" if stage_id == "dlss5" and stage.position else stage_id
        refs = {"image": current}
        if stage_id == "tiled-redraw":
            refs["conditioning"] = StageRef("input", "conditioning")
        elif stage_id == "color-match":
            refs = {"source": before_redraw, "redraw": redraw}
        elif stage_id == "blend":
            refs = {"base": base, "seedvr2": seedvr2}
        node = StageNode(node_id, stage_id, stage.revision, refs)
        nodes.append(node)
        current = StageRef(node_id, "image")
        if stage_id == "dlss5" and stage.position == "before-upscale":
            before_redraw = current
        elif stage_id == "tiled-redraw":
            redraw = current
        elif stage_id == "seedvr2":
            base = refs["image"]
            seedvr2 = current
    return StageGraph(tuple(nodes), {"base": "image", "conditioning": "conditioning"}, {"final": current})
