from dataclasses import replace

import pytest

from krea2pipe.planning import FinishStagePlan, resolve_execution_plan
from krea2pipe.stages import FINISH_SPECS, PRODUCT_SPECS, RENDER_SPECS, StageGraph, StageNode, StageRef
from krea2pipe.workflow import WorkflowConfig


def config(**kwargs):
    return WorkflowConfig(loras=[], **kwargs)


def test_finish_graph_explicitly_wires_color_and_blend():
    plan = resolve_execution_plan(config(
        run_tiled_redraw=True, run_color_match=True, run_model_upscale=True,
        run_seedvr2=True, run_blend=True, run_dlss5=True, dlss5_position="before-upscale",
    ))
    graph = plan.finish_graph
    graph.validate()
    assert [n.stage_id for n in graph.ordered()] == [
        "dlss5", "tiled-redraw", "color-match", "model-upscale", "seedvr2", "blend",
    ]
    nodes = {n.stage_id: n for n in graph.nodes}
    assert nodes["color-match"].inputs == {
        "source": StageRef("dlss5-before-upscale", "image"),
        "redraw": StageRef("tiled-redraw", "image"),
    }
    assert nodes["blend"].inputs == {
        "base": StageRef("model-upscale", "image"), "seedvr2": StageRef("seedvr2", "image"),
    }
    assert plan.as_json()["finish_graph"] == graph.as_json()


def test_render_graph_declares_conditioning_sampling_and_decode():
    plan = resolve_execution_plan(config(run_seedvr2=False, run_blend=False))
    graph = plan.render_graph
    graph.validate(RENDER_SPECS)
    assert [node.stage_id for node in graph.ordered()] == ["conditioning", "sampling", "decode"]
    assert graph.nodes[1].inputs["conditioning"] == StageRef("conditioning", "conditioning")
    assert graph.nodes[2].inputs["latent"] == StageRef("sampling", "latent")


def test_program_graph_joins_render_and_finish_ports():
    plan = resolve_execution_plan(config(run_seedvr2=True, run_blend=True))
    graph = plan.program_graph
    graph.validate({**RENDER_SPECS, **FINISH_SPECS, **PRODUCT_SPECS})
    nodes = {node.node_id: node for node in graph.nodes}
    assert nodes["finish:seedvr2"].inputs["image"] == StageRef("render:decode", "image")
    assert nodes["finish:blend"].inputs == {"base": StageRef("render:decode", "image"), "seedvr2": StageRef("finish:seedvr2", "image")}
    assert nodes["delivery:save"].inputs["image"] == StageRef("finish:blend", "image")
    assert graph.outputs["image"] == StageRef("delivery:save", "image")
    assert plan.as_json()["program_graph"] == graph.as_json()
    reviewed = resolve_execution_plan(config(run_seedvr2=False, run_blend=False, anatomy_review=True)).program_graph
    reviewed.validate({**RENDER_SPECS, **FINISH_SPECS, **PRODUCT_SPECS})
    assert next(node for node in reviewed.nodes if node.stage_id == "review").inputs["image"] == StageRef("render:decode", "image")


def test_finish_graph_allows_one_output_to_fan_out_to_multiple_consumers():
    base = StageRef("input", "base")
    graph = StageGraph((StageNode("cleanup", "cleanup", inputs={"image": base}),
                        StageNode("tonal", "tonal-balance", inputs={"image": base})),
                       {"base": "image"}, {"cleanup": StageRef("cleanup", "image"), "tonal": StageRef("tonal", "image")})
    graph.validate()
    assert [node.node_id for node in graph.ordered()] == ["cleanup", "tonal"]


def test_finish_graph_rejects_unknown_missing_or_cyclic_dependencies():
    plan = resolve_execution_plan(config(run_seedvr2=False, run_blend=False))
    for stages, message in (
        ((FinishStagePlan("blend"),), "unknown stage node 'seedvr2'"),
        ((FinishStagePlan("color-match"),), "unknown stage node 'tiled-redraw'"),
        ((FinishStagePlan("cleanup"), FinishStagePlan("cleanup")), "duplicate"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(plan, finish=stages).finish_graph.validate()
    cyclic = StageGraph((StageNode("a", "cleanup", inputs={"image": StageRef("b", "image")}),
                         StageNode("b", "cleanup", inputs={"image": StageRef("a", "image")})))
    with pytest.raises(ValueError, match="cycle"):
        cyclic.validate()
    with pytest.raises(ValueError, match="incompatible external input"):
        StageGraph((StageNode("a", "cleanup", inputs={"image": StageRef("input", "bad")}),),
                   {"bad": "latent"}).validate()
