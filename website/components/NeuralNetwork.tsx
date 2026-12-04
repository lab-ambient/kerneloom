"use client";
import { useMotionControl } from "@/components/useMotionControl";

const layers = [5, 9, 11, 9, 7, 3].map((count, layer) =>
  Array.from({ length: count }, (_, index) => ({
    id: `${layer}-${index}`,
    layer,
    index,
    x: 80 + layer * 188 + Math.sin(index * 1.2 + layer) * 13,
    y: 155 + (index - (count - 1) / 2) * 23,
  })),
);
const edges = layers.slice(0, -1).flatMap((nodes, layer) =>
  nodes.flatMap((node, index) => {
    const next = layers[layer + 1];
    return [
      ...new Set([
        Math.floor((index * next.length) / nodes.length),
        (index * 2 + 1) % next.length,
        (index * 3 + 2) % next.length,
      ]),
    ].map((target, branch) => {
      const end = next[target];
      const mid = (node.x + end.x) / 2;
      return {
        id: `${node.id}-${target}`,
        layer,
        index,
        branch,
        d: `M${node.x} ${node.y} C${mid} ${node.y},${mid} ${end.y},${end.x} ${end.y}`,
      };
    });
  }),
);
export function NeuralNetwork() {
  const motion = useMotionControl();
  return (
    <div
      className="neural-network"
      ref={motion.ref}
      data-running={motion.running}
    >
      <div className="neural-heading">
        <p>Signals through the layers.</p>
        <button
          className="motion-toggle"
          disabled={motion.reduced}
          aria-pressed={motion.enabled && !motion.reduced}
          onClick={motion.toggle}
        >
          {motion.reduced
            ? "Reduced motion"
            : motion.enabled
              ? "Pause network"
              : "Play network"}
        </button>
      </div>
      <svg
        viewBox="0 0 1100 330"
        role="img"
        aria-label="Conceptual neural network: a signal propagates from input nodes through four hidden layers to output nodes. This is an illustration, not live model execution."
      >
        {edges.map((edge) => (
          <path
            key={edge.id}
            d={edge.d}
            className="neural-connection"
            fill="none"
          />
        ))}
        {edges
          .filter(
            (edge) =>
              edge.branch === 0 || (edge.index % 3 === 0 && edge.branch === 1),
          )
          .map((edge) => (
            <path
              key={edge.id}
              d={edge.d}
              pathLength="1"
              className="neural-signal signal-loop"
              fill="none"
              style={{
                animationDelay: `${edge.layer * 0.84 + (edge.index % 4) * 0.09}s`,
              }}
            />
          ))}
        {layers.flat().map((node) => (
          <g key={node.id}>
            <circle cx={node.x} cy={node.y} r="4.3" className="neural-node" />
            <circle
              cx={node.x}
              cy={node.y}
              r="4.3"
              className="neural-activation signal-loop"
              style={{
                animationDelay: `${node.layer * 0.84 + (node.index % 4) * 0.09}s`,
              }}
            />
            <circle
              cx={node.x}
              cy={node.y}
              r="5"
              className="neural-ring signal-loop"
              style={{
                animationDelay: `${node.layer * 0.84 + (node.index % 4) * 0.09}s`,
              }}
            />
          </g>
        ))}
      </svg>
      <div className="network-stages" aria-hidden="true">
        <span>Input</span>
        <span>Hidden representations</span>
        <span>Output</span>
      </div>
      <div className="neural-caption">
        <span>Receive. Propagate. Represent.</span>
        <span>Concept illustration · not live inference</span>
      </div>
    </div>
  );
}
