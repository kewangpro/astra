"use client";

import { useEffect, useMemo, useRef, useState, useCallback } from "react";
import type { CSSProperties, PointerEvent } from "react";

// Face order matches the engine: 0 U, 1 D, 2 F, 3 B, 4 L, 5 R.
// Each face holds 9 stickers in reading order (row-major), as seen from outside the cube.
export const FACE_COLORS = [
  "#f8fafc", // U white
  "#eab308", // D yellow
  "#22c55e", // F green
  "#3b82f6", // B blue
  "#f97316", // L orange
  "#ef4444", // R red
];

export const MOVE_NAMES = [
  "U", "U'", "D", "D'", "F", "F'", "B", "B'", "L", "L'", "R", "R'",
];

const S = 54; // one cubie, in px
const GAP = 4; // dark gap around each sticker
const BODY = "#0b1220";

// Rotation that turns a flat element (normal +z, toward the viewer) to face outward on each cube face.
const FACE_ROTATION = [
  "rotateX(90deg)", // U
  "rotateX(-90deg)", // D
  "", // F
  "rotateY(180deg)", // B
  "rotateY(-90deg)", // L
  "rotateY(90deg)", // R
];

type Cell = [number, number, number];

/**
 * Cubie cell (x right, y up, z toward viewer, each in -1..1) of sticker `i` on `face`.
 * Verified against the engine's corner and edge sticker groups: every sticker of one
 * cubie maps to the same cell.
 */
function cellOf(face: number, i: number): Cell {
  const r = Math.floor(i / 3);
  const c = i % 3;
  switch (face) {
    case 0: return [c - 1, 1, r - 1]; // U: bottom row touches F
    case 1: return [c - 1, -1, 1 - r]; // D: top row touches F
    case 2: return [c - 1, 1 - r, 1]; // F
    case 3: return [1 - c, 1 - r, -1]; // B: seen from behind
    case 4: return [-1, 1 - r, c - 1]; // L: column 0 is the back
    default: return [1, 1 - r, 1 - c]; // R: column 0 is the front
  }
}

// Which cubies a turn of each face moves.
const IN_LAYER: ((c: Cell) => boolean)[] = [
  (c) => c[1] === 1, // U
  (c) => c[1] === -1, // D
  (c) => c[2] === 1, // F
  (c) => c[2] === -1, // B
  (c) => c[0] === -1, // L
  (c) => c[0] === 1, // R
];

// Clockwise turn as seen from outside each face, as a CSS rotation (checked against the engine in
// tests/unit/test_rubiks_cube_env.py::test_viewer_layer_rotation_matches_engine_for_every_move).
const CW_TURN: { axis: "X" | "Y" | "Z"; deg: number }[] = [
  { axis: "Y", deg: -90 }, // U
  { axis: "Y", deg: 90 }, // D
  { axis: "Z", deg: 90 }, // F
  { axis: "Z", deg: -90 }, // B
  { axis: "X", deg: -90 }, // L
  { axis: "X", deg: 90 }, // R
];

interface CubieDef {
  key: string;
  cell: Cell;
  /** Exterior stickers on this cubie: which face, and which sticker index of that face. */
  stickers: Map<number, number>;
}

const CUBIES: CubieDef[] = (() => {
  const byCell = new Map<string, CubieDef>();
  for (let x = -1; x <= 1; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = -1; z <= 1; z++) {
        const key = `${x},${y},${z}`;
        byCell.set(key, { key, cell: [x, y, z], stickers: new Map() });
      }
    }
  }
  for (let face = 0; face < 6; face++) {
    for (let i = 0; i < 9; i++) {
      const [x, y, z] = cellOf(face, i);
      byCell.get(`${x},${y},${z}`)!.stickers.set(face, i);
    }
  }
  return Array.from(byCell.values());
})();

const DEFAULT_VIEW = { rx: -28, ry: -38 };

/**
 * Camera aim that favors the turning face without going flat-on (that looks 2D).
 * Each view keeps ~25–35° of secondary tilt so two neighboring faces stay visible.
 */
const VIEW_FOR_FACE: { rx: number; ry: number }[] = [
  { rx: -55, ry: -32 }, // U — look down, still show F+R
  { rx: 55, ry: -32 }, // D — look up from below, still show F+R
  { rx: -28, ry: -28 }, // F — front-biased isometric (near default)
  { rx: -28, ry: 152 }, // B — back-biased isometric
  { rx: -28, ry: 55 }, // L — left-biased isometric
  { rx: -28, ry: -55 }, // R — right-biased isometric
];

function shortestRy(from: number, to: number): number {
  let delta = ((to - from) % 360 + 540) % 360 - 180;
  return from + delta;
}

/** Camera settle duration (must match RubiksPlayer move budget). */
export function rubiksViewMs(turnMs: number): number {
  return Math.min(320, Math.max(220, Math.round(turnMs)));
}

/** Hold after the camera settles, before the layer turns. */
export function rubiksPauseMs(turnMs: number): number {
  return Math.min(200, Math.max(140, Math.round(turnMs * 0.7)));
}

/** Full move: aim camera → pause → layer turn. */
export function rubiksMoveBudgetMs(turnMs: number): number {
  return rubiksViewMs(turnMs) + rubiksPauseMs(turnMs) + turnMs + 40;
}

/** One animated turn: the cube as it was before the move, and the move (0..11, see MOVE_NAMES). */
export interface CubeTurn {
  id: number;
  move: number;
  from: number[][];
}

interface Props {
  faces: number[][];
  turn?: CubeTurn | null;
  /** Duration of the turn animation in ms. */
  turnMs?: number;
  /** Bump to ease the camera back to the default isometric view. */
  viewResetToken?: number;
}

export function RubiksCube3D({
  faces,
  turn = null,
  turnMs = 200,
  viewResetToken = 0,
}: Props) {
  const [view, setView] = useState(DEFAULT_VIEW);
  const [dragging, setDragging] = useState(false);
  const [viewEasing, setViewEasing] = useState(false);
  const [anim, setAnim] = useState<{ turn: CubeTurn; go: boolean } | null>(null);
  const last = useRef<{ x: number; y: number } | null>(null);
  const draggingRef = useRef(false);

  useEffect(() => {
    if (!viewResetToken) return;
    setView((v) => ({
      rx: DEFAULT_VIEW.rx,
      ry: shortestRy(v.ry, DEFAULT_VIEW.ry),
    }));
    setViewEasing(true);
    const t = window.setTimeout(() => setViewEasing(false), 320);
    return () => window.clearTimeout(t);
  }, [viewResetToken]);

  // Sequence: aim camera → pause → layer turn. Hold pre-move stickers until the
  // layer finishes so there is no jump. Do not overlap camera and turn.
  useEffect(() => {
    if (!turn) {
      setAnim(null);
      return;
    }
    const reduce =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const face = Math.floor(turn.move / 2);
    const target = VIEW_FOR_FACE[face] ?? DEFAULT_VIEW;
    const settle = draggingRef.current || reduce ? 0 : rubiksViewMs(turnMs);
    const pause = settle > 0 ? rubiksPauseMs(turnMs) : 0;
    let raf1 = 0;
    let raf2 = 0;

    if (!draggingRef.current) {
      setView((v) => ({ rx: target.rx, ry: shortestRy(v.ry, target.ry) }));
      setViewEasing(!reduce && settle > 0);
    }
    if (reduce) {
      setAnim(null);
      return;
    }

    // Hold at pre-move pose through camera + pause; only then spin the layer.
    setAnim({ turn, go: false });
    const startLayer = window.setTimeout(() => {
      raf1 = requestAnimationFrame(() => {
        raf2 = requestAnimationFrame(() => setAnim({ turn, go: true }));
      });
    }, settle + pause);
    const done = window.setTimeout(
      () => setAnim(null),
      settle + pause + turnMs + 30,
    );
    const easeOff = window.setTimeout(() => setViewEasing(false), settle + 40);
    return () => {
      cancelAnimationFrame(raf1);
      cancelAnimationFrame(raf2);
      window.clearTimeout(startLayer);
      window.clearTimeout(done);
      window.clearTimeout(easeOff);
    };
  }, [turn, turnMs]);

  const onPointerDown = useCallback((e: PointerEvent<HTMLDivElement>) => {
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Capture is best-effort; dragging still works while the pointer stays over the cube.
    }
    last.current = { x: e.clientX, y: e.clientY };
    draggingRef.current = true;
    setViewEasing(false);
    setDragging(true);
  }, []);

  const onPointerMove = useCallback((e: PointerEvent<HTMLDivElement>) => {
    if (!last.current) return;
    const dx = e.clientX - last.current.x;
    const dy = e.clientY - last.current.y;
    last.current = { x: e.clientX, y: e.clientY };
    setView((v) => ({ rx: v.rx - dy * 0.6, ry: v.ry + dx * 0.6 }));
  }, []);

  const endDrag = useCallback(() => {
    last.current = null;
    draggingRef.current = false;
    setDragging(false);
  }, []);

  const shown = anim ? anim.turn.from : faces;
  const moving = anim ? Math.floor(anim.turn.move / 2) : -1;
  const ccw = anim ? anim.turn.move % 2 === 1 : false;
  const go = anim?.go ?? false;
  const angle = go ? (ccw ? -CW_TURN[moving].deg : CW_TURN[moving].deg) : 0;
  const viewMs = rubiksViewMs(turnMs);

  const cubies = useMemo(
    () =>
      CUBIES.map((cubie) => {
        const [x, y, z] = cubie.cell;
        const place = `translate3d(${x * S}px, ${-y * S}px, ${z * S}px)`;
        const turning = moving >= 0 && IN_LAYER[moving](cubie.cell);
        const style: CSSProperties = {
          left: 0,
          top: 0,
          width: 0,
          height: 0,
          transformStyle: "preserve-3d",
          transform: turning ? `rotate${CW_TURN[moving].axis}(${angle}deg) ${place}` : place,
          transition: turning && go ? `transform ${turnMs}ms cubic-bezier(0.4, 0, 0.2, 1)` : "none",
        };
        return (
          <div key={cubie.key} className="absolute" style={style}>
            {FACE_ROTATION.map((rot, f) => {
              const index = cubie.stickers.get(f);
              const color = index === undefined ? null : FACE_COLORS[shown[f]?.[index] ?? f] ?? "#64748b";
              return (
                <div
                  key={f}
                  className="absolute"
                  style={{
                    width: S,
                    height: S,
                    left: -S / 2,
                    top: -S / 2,
                    background: BODY,
                    backfaceVisibility: "hidden",
                    transform: `${rot} translateZ(${S / 2}px)`,
                  }}
                >
                  {color && (
                    <div
                      className="absolute"
                      style={{
                        inset: GAP / 2,
                        borderRadius: 7,
                        background: color,
                        boxShadow:
                          "inset 0 0 0 1px rgba(15,23,42,0.35), inset 0 3px 6px rgba(255,255,255,0.18)",
                      }}
                    />
                  )}
                </div>
              );
            })}
          </div>
        );
      }),
    [shown, moving, angle, go, turnMs],
  );

  return (
    <div className="flex flex-col items-center gap-2 select-none">
      <div
        className={`relative rounded-lg bg-[#0f172a] border border-[rgba(20,184,166,0.12)] shadow-inner ${
          dragging ? "cursor-grabbing" : "cursor-grab"
        }`}
        style={{ width: 330, height: 330, perspective: 1000, touchAction: "none" }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={() => setView(DEFAULT_VIEW)}
        role="img"
        aria-label="Rubik's Cube, drag to rotate"
      >
        <div
          className="absolute"
          style={{
            left: "50%",
            top: "50%",
            width: 0,
            height: 0,
            transformStyle: "preserve-3d",
            transform: `rotateX(${view.rx}deg) rotateY(${view.ry}deg)`,
            transition:
              viewEasing && !dragging
                ? `transform ${viewMs}ms cubic-bezier(0.4, 0, 0.2, 1)`
                : "none",
          }}
        >
          {cubies}
        </div>

      </div>

      <div className="flex items-center gap-3 text-[10px] text-[#64748b]">
        <span>Drag to rotate</span>
        <button
          type="button"
          onClick={() => setView(DEFAULT_VIEW)}
          className="px-1.5 py-0.5 rounded border border-[rgba(255,255,255,0.08)] text-[#94a3b8] hover:text-[#e2e8f0] hover:border-[rgba(20,184,166,0.4)] transition-colors"
        >
          Reset view
        </button>
      </div>
    </div>
  );
}

const NET_FACE_NAMES = ["U", "D", "F", "B", "L", "R"] as const;
const NET_CELL = 14;
const NET_GAP = 2;

/** Cross net of all six faces: U on top, L F R B across, D under F. */
export function RubiksCubeNet({ faces }: { faces: number[][] }) {
  const faceTile = (face: number) => {
    const stickers = faces[face] ?? Array(9).fill(face);
    return (
      <div key={face} className="flex flex-col items-center gap-0.5">
        <div
          className="grid grid-cols-3 rounded-sm bg-[#0b1220] p-[2px]"
          style={{ gap: NET_GAP, width: NET_CELL * 3 + NET_GAP * 2 + 4 }}
          aria-label={`${NET_FACE_NAMES[face]} face`}
        >
          {stickers.map((colorIdx, i) => (
            <div
              key={i}
              style={{
                width: NET_CELL,
                height: NET_CELL,
                borderRadius: 2,
                background: FACE_COLORS[colorIdx] ?? FACE_COLORS[face],
                boxShadow: "inset 0 0 0 1px rgba(15,23,42,0.35)",
              }}
            />
          ))}
        </div>
        <span className="text-[9px] font-mono text-[#64748b] leading-none">{NET_FACE_NAMES[face]}</span>
      </div>
    );
  };

  return (
    <div className="flex flex-col items-center gap-2 select-none">
      <div
        className="relative rounded-lg bg-[#0f172a] border border-[rgba(20,184,166,0.12)] px-3 py-2.5"
        role="img"
        aria-label="Rubik's Cube face net, all six faces"
      >
        <div
          className="grid gap-1.5"
          style={{
            gridTemplateColumns: "repeat(4, auto)",
            gridTemplateRows: "repeat(3, auto)",
            justifyItems: "center",
            alignItems: "center",
          }}
        >
          <div style={{ gridColumn: 2, gridRow: 1 }}>{faceTile(0)}</div>
          <div style={{ gridColumn: 1, gridRow: 2 }}>{faceTile(4)}</div>
          <div style={{ gridColumn: 2, gridRow: 2 }}>{faceTile(2)}</div>
          <div style={{ gridColumn: 3, gridRow: 2 }}>{faceTile(5)}</div>
          <div style={{ gridColumn: 4, gridRow: 2 }}>{faceTile(3)}</div>
          <div style={{ gridColumn: 2, gridRow: 3 }}>{faceTile(1)}</div>
        </div>
      </div>
      <span className="text-[10px] text-[#64748b]">All faces</span>
    </div>
  );
}
