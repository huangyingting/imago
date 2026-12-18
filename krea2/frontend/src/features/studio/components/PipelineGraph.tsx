import type { StageGraph, StageRef } from "../../../types/api";
import type { ComposerTranslate } from "../text";

interface GraphNode {
  id: string;
  stage: string;
  kind: "input" | "stage" | "output";
  inputs: Record<string, StageRef>;
  output?: string;
}

interface GraphEdge { source: string; target: string; port: string }
interface PositionedNode extends GraphNode { x: number; y: number }

const WIDTH = 158;
const HEIGHT = 70;
const GAP = 42;
const PAD = 12;

function graphNodes(render?: StageGraph, finish?: StageGraph, stages: Array<{ id: string }> = []) {
  const nodes = new Map<string, GraphNode>();
  const edges: GraphEdge[] = [];
  const external = (port: string) => {
    const id = `input:${port}`;
    if (!nodes.has(id)) nodes.set(id, { id, stage: port, kind: "input", inputs: {}, output: port });
    return id;
  };
  const add = (graph: StageGraph | undefined, prefix: string) => {
    for (const node of graph?.nodes ?? []) nodes.set(`${prefix}:${node.id}`, {
      id: `${prefix}:${node.id}`, stage: node.stage, kind: "stage", inputs: {},
    });
  };
  add(render, "render"); add(finish, "finish");
  if (!render && !finish) {
    nodes.set("input:base", { id: "input:base", stage: "base", kind: "input", inputs: {}, output: "image" });
    let previous = "input:base";
    for (const stage of stages) {
      const id = `finish:${stage.id}`;
      nodes.set(id, { id, stage: stage.id, kind: "stage", inputs: {} });
      edges.push({ source: previous, target: id, port: "image" });
      previous = id;
    }
  }
  const renderOutput = render?.outputs.image;
  const renderConditioning = render?.nodes.find((node) => node.stage === "conditioning");
  const resolve = (ref: StageRef, prefix: string) => {
    if (ref.node !== "input") return `${prefix}:${ref.node}`;
    if (prefix === "finish" && ref.port === "base" && renderOutput) return `render:${renderOutput.node}`;
    if (prefix === "finish" && ref.port === "conditioning" && renderConditioning) return `render:${renderConditioning.id}`;
    return external(ref.port);
  };
  for (const [graph, prefix] of [[render, "render"], [finish, "finish"]] as const) {
    for (const node of graph?.nodes ?? []) {
      const target = `${prefix}:${node.id}`;
      const current = nodes.get(target)!;
      current.inputs = node.inputs;
      for (const [port, ref] of Object.entries(node.inputs)) edges.push({ source: resolve(ref, prefix), target, port });
    }
  }
  const output = finish?.outputs.final ?? renderOutput;
  if (output) {
    const source = output.node === "input" ? external(output.port) : `${finish?.outputs.final ? "finish" : "render"}:${output.node}`;
    if (finish?.outputs.final?.node === "input" && output.port === "base" && renderOutput) {
      nodes.set("output:final", { id: "output:final", stage: "final", kind: "output", inputs: {} });
      edges.push({ source: `render:${renderOutput.node}`, target: "output:final", port: "image" });
    } else if (nodes.has(source)) {
      nodes.set("output:final", { id: "output:final", stage: "final", kind: "output", inputs: {} });
      edges.push({ source, target: "output:final", port: "image" });
    }
  }
  return { nodes, edges };
}

export function PipelineGraph({ render, finish, stages, text }: {
  render?: StageGraph;
  finish?: StageGraph;
  stages?: Array<{ id: string }>;
  text: ComposerTranslate;
}) {
  const { nodes, edges } = graphNodes(render, finish, stages);
  const levels = new Map<string, number>();
  const visiting = new Set<string>();
  const depth = (id: string): number => {
    if (levels.has(id)) return levels.get(id)!;
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const incoming = edges.filter((edge) => edge.target === id);
    const result = incoming.length ? Math.max(...incoming.map((edge) => depth(edge.source))) + 1 : 0;
    visiting.delete(id); levels.set(id, result); return result;
  };
  for (const node of nodes.values()) depth(node.id);
  const rows = new Map<number, number>();
  const positioned: PositionedNode[] = Array.from(nodes.values()).map((node) => {
    const level = levels.get(node.id) ?? 0;
    const row = rows.get(level) ?? 0; rows.set(level, row + 1);
    return { ...node, x: PAD + level * (WIDTH + GAP), y: PAD + row * (HEIGHT + 18) };
  });
  const byId = new Map(positioned.map((node) => [node.id, node]));
  const width = Math.max(1, ...positioned.map((node) => node.x + WIDTH + PAD));
  const height = Math.max(1, ...positioned.map((node) => node.y + HEIGHT + PAD)) + 28;
  const incoming = (id: string) => edges.filter((edge) => edge.target === id).length;
  const outgoing = (id: string) => edges.filter((edge) => edge.source === id).length;
  const labels: Record<string, string> = { text: "Text", references: "References", mask: "Mask", base: "Base image", final: "Final image", conditioning: "Conditioning", sampling: "Sampling", decode: "Decode", sample: "Sample", "tiled-redraw": "Tiled redraw", "color-match": "ColorMatch", "model-upscale": "Model upscale", seedvr2: "SeedVR2", blend: "Final blend", cleanup: "Artifact cleanup", restoration: "Restoration", "tonal-balance": "Tonal correction", dlss5: "DLSS 5" };
  const label = (node: GraphNode) => text(labels[node.stage] ?? node.stage);
  return <section className="pipeline-graph" aria-label={text("Stage connections")}>
    <header><strong>{text("Stage connections")}</strong><span>{text("fan-in: multiple inputs · fan-out: shared output")}</span></header>
    <div className="pipeline-graph__scroll"><div className="pipeline-graph__canvas" style={{ width, height }}>
      <svg width={width} height={height} aria-hidden="true">
        <defs><marker id="pipeline-graph-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" /></marker></defs>
        {edges.map((edge, index) => {
          const source = byId.get(edge.source), target = byId.get(edge.target);
          if (!source || !target) return null;
          const x1 = source.x + WIDTH, y1 = source.y + HEIGHT / 2, x2 = target.x, y2 = target.y + HEIGHT / 2;
          const skip = (levels.get(target.id) ?? 0) - (levels.get(source.id) ?? 0) > 1;
          const lane = height - 10 - (index % 3) * 6;
          const path = skip ? `M${x1} ${y1} C${x1 + 20} ${y1},${x1 + 20} ${lane},${x1 + GAP / 2} ${lane} L${x2 - GAP / 2} ${lane} C${x2 - 20} ${lane},${x2 - 20} ${y2},${x2} ${y2}` : `M${x1} ${y1} C${x1 + GAP / 2} ${y1},${x2 - GAP / 2} ${y2},${x2} ${y2}`;
          return <path key={`${edge.source}-${edge.target}-${edge.port}`} data-source={edge.source} data-target={edge.target} data-port={edge.port} d={path} markerEnd="url(#pipeline-graph-arrow)" />;
        })}
      </svg>
      {positioned.map((node) => <article key={node.id} className="pipeline-graph__node" data-stage={node.stage} data-kind={node.kind} style={{ left: node.x, top: node.y, width: WIDTH, height: HEIGHT }} title={Object.keys(node.inputs).join(", ")}>
        <strong>{label(node)}</strong>
        {node.kind === "stage" && <small>{node.stage}</small>}
        {incoming(node.id) > 1 && <span>fan-in {incoming(node.id)}</span>}
        {outgoing(node.id) > 1 && <span>fan-out {outgoing(node.id)}</span>}
      </article>)}
    </div></div>
    <ul className="sr-only">{edges.map((edge) => <li key={`${edge.source}-${edge.target}-${edge.port}`}>{edge.source} to {edge.target}: {edge.port}</li>)}</ul>
  </section>;
}
