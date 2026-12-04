"use client";
import { useEffect, useRef, useState } from "react";
import { useMotionControl } from "@/components/useMotionControl";

function strand(i: number, progress: number) {
  const spread = 50 + i * 17.4;
  const packed = 237 + Math.floor(i / 4) * 23 + ((i % 4) - 1.5) * 1.2;
  const mix = (a: number, b: number) => a + (b - a) * progress;
  const twist = Math.sin(progress * Math.PI) * Math.sin(i * 0.19) * 45;
  const x = mix(spread, packed);
  const midpoint = (a: number, b: number, c: number, d: number) =>
    (a + 3 * b + 3 * c + d) / 8;
  const upper = midpoint(
    x,
    mix(610 - i * 15, packed - 85) + twist,
    mix(70 + i * 14, packed + 85) - twist,
    mix(80 + i * 15.5, packed),
  );
  const lower = midpoint(
    mix(80 + i * 15.5, packed),
    mix(90 + i * 17, packed - 85) - twist,
    mix(600 - i * 15, packed + 85) + twist,
    x,
  );
  return {
    x,
    nodes: [
      { x: upper, y: 126.75 },
      { x: lower, y: 305.125 },
    ],
    d: `M ${x} 34 C ${mix(610 - i * 15, packed - 85) + twist} 110, ${mix(70 + i * 14, packed + 85) - twist} 145, ${mix(80 + i * 15.5, packed)} 215 C ${mix(90 + i * 17, packed - 85) - twist} 285, ${mix(600 - i * 15, packed + 85) + twist} 325, ${x} 396`,
  };
}

export function Weave() {
  const motion = useMotionControl();
  const [compact, setCompact] = useState(false);
  const [progress, setProgress] = useState(0);
  const [moving, setMoving] = useState(false);
  const current = useRef(0);
  useEffect(() => {
    const target = compact ? 1 : 0;
    const from = current.current;
    const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0;
    const finish = () => {
      cancelAnimationFrame(frame);
      current.current = target;
      setProgress(target);
      setMoving(false);
    };
    if (preference.matches || from === target) {
      finish();
      return;
    }
    setMoving(true);
    const start = performance.now();
    const step = (time: number) => {
      const t = Math.min(1, (time - start) / 1150);
      const eased = 1 - Math.pow(1 - t, 4);
      current.current = from + (target - from) * eased;
      setProgress(current.current);
      if (t < 1) frame = requestAnimationFrame(step);
      else setMoving(false);
    };
    frame = requestAnimationFrame(step);
    const changed = () => {
      if (preference.matches) finish();
    };
    preference.addEventListener("change", changed);
    return () => {
      cancelAnimationFrame(frame);
      preference.removeEventListener("change", changed);
    };
  }, [compact]);

  return (
    <div
      className={`weave ${compact ? "compact" : ""} ${moving ? "weave-moving" : ""}`}
      ref={motion.ref}
      data-running={motion.running}
    >
      <div className="weave-toolbar">
        <span>Precision, with purpose.</span>
        <div role="group" aria-label="Conceptual precision illustration">
          <button aria-pressed={!compact} onClick={() => setCompact(false)}>
            FP32
          </button>
          <button aria-pressed={compact} onClick={() => setCompact(true)}>
            INT8
          </button>
        </div>
      </div>
      <svg
        viewBox="0 0 640 430"
        preserveAspectRatio="none"
        role="img"
        aria-label={`${compact ? "INT8: a compact eight-bundle braid" : "FP32: an expanded thirty-two-strand field"}. Concept illustration, not measured model behavior.`}
      >
        <ellipse
          cx="320"
          cy="215"
          rx={270 - progress * 155}
          ry={150 + progress * 33}
          fill="none"
          stroke="var(--thread-muted)"
          strokeOpacity=".23"
          strokeDasharray="3 9"
        />
        {Array.from({ length: 32 }, (_, i) => {
          const { x, d, nodes } = strand(i, progress);
          const color =
            i % 4 === 0
              ? "var(--thread-accent)"
              : i % 4 === 1
                ? "var(--accent)"
                : "var(--thread-muted)";
          return (
            <g key={i}>
              <path
                className="weave-strand"
                d={d}
                fill="none"
                stroke={color}
                strokeWidth={1.3 + progress * 0.5}
                strokeOpacity={i % 4 === 0 ? 0.95 : 0.65}
              />
              <circle cx={x} cy="34" r={2.3 - progress * 0.7} fill={color} />
              <circle cx={x} cy="396" r={2.3 - progress * 0.7} fill={color} />
              {i % 4 === 0 &&
                nodes.map((node, j) => (
                  <g key={j}>
                    <circle
                      cx={node.x}
                      cy={node.y}
                      r="3"
                      className="weave-neuron"
                    />
                    <circle
                      cx={node.x}
                      cy={node.y}
                      r="3"
                      className="weave-neuron-active signal-loop"
                      style={{
                        animationDelay: `${i * 0.035 + (j === 0 ? 1.25 : 3.15)}s`,
                      }}
                    />
                  </g>
                ))}
              {i % 4 === 0 && (
                <path
                  className="weave-signal signal-loop"
                  d={d}
                  pathLength="1"
                  fill="none"
                  stroke="var(--thread-accent)"
                  strokeWidth="4"
                  strokeLinecap="round"
                  strokeDasharray=".025 .975"
                  style={{ animationDelay: `${i * 0.035}s` }}
                />
              )}
            </g>
          );
        })}
      </svg>
      <div className="weave-state" aria-live="polite">
        <span>{compact ? "8-bit integer" : "32-bit floating point"}</span>
        <span>
          {compact
            ? "Gathered into a tighter weave"
            : "An expanded field of precision"}
        </span>
      </div>
      <div className="weave-caption">
        <span>Concept illustration · signal propagation</span>
        <button
          className="motion-toggle"
          disabled={motion.reduced}
          aria-pressed={motion.enabled && !motion.reduced}
          onClick={motion.toggle}
        >
          {motion.reduced
            ? "Reduced motion"
            : motion.enabled
              ? "Pause signals"
              : "Play signals"}
        </button>
      </div>
    </div>
  );
}
