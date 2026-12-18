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

const WIDTH = 140;
const HEIGHT = 70;
const GAP = 18;
const PAD = 8;

const STAGE_LABELS: Record<string, string> = { text: "Text", references: "References", mask: "Mask", base: "Base image", final: "Final image", conditioning: "Prepare inputs", sampling: "Generate base", decode: "Make image", sample: "Generate image", review: "Review", delivery: "Save", "tiled-redraw": "Refine detail", "color-match": "Match color", "model-upscale": "Model upscale", seedvr2: "Upscale (SeedVR2)", blend: "Blend detail", cleanup: "Artifact cleanup", restoration: "Restoration", "tonal-balance": "Tonal correction", dlss5: "DLSS 5" };
const PORT_LABELS: Record<string, string> = { text: "Text", references: "References", mask: "Mask", base: "Base image", image: "Image", source: "Source image", redraw: "Refine detail", seedvr2: "SeedVR2", conditioning: "Prepare inputs", latent: "Latent" };
export const stageLabel = (stage: string) => STAGE_LABELS[stage] ?? stage;
export const portLabel = (port: string) => PORT_LABELS[port] ?? port;

function graphNodes(render?: StageGraph, finish?: StageGraph, stages: Array<{ id: string }> = [], program?: StageGraph) {
  const nodes = new Map<string, GraphNode>();
  const edges: GraphEdge[] = [];
  if (program) {
    for (const node of program.nodes) nodes.set(node.id, { id: node.id, stage: node.stage, kind: "stage", inputs: node.inputs });
    for (const node of program.nodes) for (const [port, ref] of Object.entries(node.inputs)) {
      const source = ref.node === "input" ? `input:${ref.port}` : ref.node;
      if (ref.node === "input" && !nodes.has(source)) nodes.set(source, { id: source, stage: ref.port, kind: "input", inputs: {}, output: ref.port });
      edges.push({ source, target: node.id, port });
    }
    if (program.outputs.image) {
      const ref = program.outputs.image;
      const source = ref.node === "input" ? `input:${ref.port}` : ref.node;
      if (ref.node === "input" && !nodes.has(source)) nodes.set(source, { id: source, stage: ref.port, kind: "input", inputs: {}, output: ref.port });
      nodes.set("output:final", { id: "output:final", stage: "final", kind: "output", inputs: {} });
      edges.push({ source, target: "output:final", port: ref.port });
    }
    return { nodes, edges };
  }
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

export function PipelineGraph({ render, finish, stages, program, selected, onSelect, text }: {
  render?: StageGraph;
  finish?: StageGraph;
  stages?: Array<{ id: string }>;
  program?: StageGraph;
  selected?: string;
  onSelect?: (stage: string) => void;
  text: ComposerTranslate;
}) {
  const { nodes, edges } = graphNodes(render, finish, stages, program);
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
  const stageLevels = Array.from(nodes.values()).filter((node) => node.kind === "stage").map((node) => levels.get(node.id) ?? 0);
  const offset = stageLevels.length ? Math.min(...stageLevels) : 0;
  const positioned: PositionedNode[] = Array.from(nodes.values()).filter((node) => node.kind === "stage").map((node) => {
    const level = (levels.get(node.id) ?? 0) - offset;
    const row = rows.get(level) ?? 0; rows.set(level, row + 1);
    return { ...node, x: PAD + level * (WIDTH + GAP), y: PAD + row * (HEIGHT + 18) };
  });
  const byId = new Map(positioned.map((node) => [node.id, node]));
  const width = Math.max(1, ...positioned.map((node) => node.x + WIDTH + PAD));
  const height = Math.max(1, ...positioned.map((node) => node.y + HEIGHT + PAD)) + 28;
  const incoming = (id: string) => edges.filter((edge) => edge.target === id).length;
  const outgoing = (id: string) => edges.filter((edge) => edge.source === id).length;
  const label = (node: GraphNode) => text(stageLabel(node.stage));
  return <section className="pipeline-graph" aria-label={text("Processing flow")}>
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
          return <path key={`${edge.source}-${edge.target}-${edge.port}`} data-source={edge.source} data-target={edge.target} data-port={edge.port} data-skip={skip} d={path} markerEnd="url(#pipeline-graph-arrow)" />;
        })}
      </svg>
      {positioned.map((node) => <article key={node.id} className="pipeline-graph__node" data-stage={node.stage} data-kind={node.kind} data-selected={selected === node.stage} style={{ left: node.x, top: node.y, width: WIDTH, height: HEIGHT }} title={Object.keys(node.inputs).join(", ")} tabIndex={node.kind === "stage" && onSelect ? 0 : undefined} onClick={() => node.kind === "stage" && onSelect?.(node.stage)} onKeyDown={(event) => { if (node.kind === "stage" && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); onSelect?.(node.stage); } }}>
        <strong>{label(node)}</strong>
        {node.kind === "stage" && <small>{node.stage}</small>}
        {incoming(node.id) > 1 && <span>{text("{count} inputs", { count: incoming(node.id) })}</span>}
        {outgoing(node.id) > 1 && <span>{text("{count} outputs", { count: outgoing(node.id) })}</span>}
      </article>)}
    </div></div>
    <ul className="sr-only">{edges.map((edge) => <li key={`${edge.source}-${edge.target}-${edge.port}`}>{edge.source} to {edge.target}: {edge.port}</li>)}</ul>
  </section>;
}
