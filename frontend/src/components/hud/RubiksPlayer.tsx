"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { PolicyInspector, PolicyTelemetry } from "./PolicyInspector";
import { policyPlayUrl } from "@/lib/playWs";

const FACE_COLORS = [
  "#f8fafc", // U white
  "#eab308", // D yellow
  "#22c55e", // F green
  "#3b82f6", // B blue
  "#f97316", // L orange
  "#ef4444", // R red
];

const CELL = 22;
const GAP = 2;
const FACE = 3 * CELL + 2 * GAP;
const PAD = 12;
const CANVAS_W = PAD * 2 + FACE * 4 + GAP * 3;
const CANVAS_H = PAD * 2 + FACE * 3 + GAP * 2;

// Net layout positions (col, row) for U D F B L R
const FACE_POS: Record<number, [number, number]> = {
  0: [1, 0], // U
  1: [1, 2], // D
  2: [1, 1], // F
  3: [3, 1], // B
  4: [0, 1], // L
  5: [2, 1], // R
};

interface Frame {
  type: "frame" | "episode_end" | "error";
  grid?: number[];
  faces?: number[][];
  episode?: number;
  step?: number;
  episode_reward?: number;
  done?: boolean;
  message?: string;
  heuristic?: number;
  solved?: number;
  scramble_moves?: number;
  q_values?: Record<string, number>;
  action_probs?: Record<string, number>;
  entropy?: number | null;
  selected_action?: string;
}

function facesFromGrid(grid: number[]): number[][] {
  const out: number[][] = [];
  for (let f = 0; f < 6; f++) out.push(grid.slice(f * 9, f * 9 + 9));
  return out;
}

function drawCube(
  ctx: CanvasRenderingContext2D,
  faces: number[][],
  solved: boolean,
) {
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

  for (let f = 0; f < 6; f++) {
    const [fc, fr] = FACE_POS[f];
    const ox = PAD + fc * (FACE + GAP);
    const oy = PAD + fr * (FACE + GAP);
    const stickers = faces[f] || new Array(9).fill(f);
    for (let i = 0; i < 9; i++) {
      const r = Math.floor(i / 3);
      const c = i % 3;
      const x = ox + c * (CELL + GAP);
      const y = oy + r * (CELL + GAP);
      const color = FACE_COLORS[stickers[i] ?? f] ?? "#64748b";
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(x, y, CELL, CELL, 3);
      ctx.fill();
      ctx.strokeStyle = "rgba(15,23,42,0.55)";
      ctx.strokeRect(x + 0.5, y + 0.5, CELL - 1, CELL - 1);
    }
  }

  if (solved) {
    ctx.fillStyle = "rgba(16, 185, 129, 0.18)";
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    ctx.fillStyle = "#34d399";
    ctx.font = "bold 18px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("SOLVED", CANVAS_W / 2, CANVAS_H / 2);
  }
}

interface Props {
  missionId?: string;
  modelId?: string;
  envId?: string;
}

export function RubiksPlayer({ missionId, modelId, envId = "RubiksCube-v0" }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const [playing, setPlaying] = useState(false);
  const [episode, setEpisode] = useState(0);
  const [step, setStep] = useState(0);
  const [heuristic, setHeuristic] = useState(0);
  const [solved, setSolved] = useState(false);
  const [scramble, setScramble] = useState(0);
  const [reward, setReward] = useState(0);
  const [speed, setSpeed] = useState(6);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [policyTelemetry, setPolicyTelemetry] = useState<PolicyTelemetry | null>(null);

  const stop = useCallback(() => {
    wsRef.current?.close();
    wsRef.current = null;
    setPlaying(false);
    setLoading(false);
  }, []);

  const start = useCallback(() => {
    if (wsRef.current) return;
    setError(null);
    setLoading(true);

    const ws = new WebSocket(policyPlayUrl({ modelId, missionId }, envId, speed));
    wsRef.current = ws;

    ws.onopen = () => {
      setPlaying(true);
      setLoading(false);
    };

    ws.onmessage = (e) => {
      const frame: Frame = JSON.parse(e.data as string);
      if (frame.type === "frame") {
        const faces =
          frame.faces ??
          (frame.grid && frame.grid.length >= 54 ? facesFromGrid(frame.grid) : []);
        const isSolved = Boolean(frame.solved) || Boolean(frame.done && frame.heuristic === 0);
        const ctx = canvasRef.current?.getContext("2d");
        if (ctx && faces.length === 6) drawCube(ctx, faces, isSolved);

        if (frame.step !== undefined) setStep(frame.step);
        if (frame.episode) setEpisode(frame.episode);
        if (frame.heuristic !== undefined) setHeuristic(frame.heuristic);
        if (frame.scramble_moves !== undefined) setScramble(frame.scramble_moves);
        if (frame.episode_reward !== undefined) setReward(frame.episode_reward);
        setSolved(isSolved);
        if (frame.q_values || frame.action_probs || frame.selected_action) {
          setPolicyTelemetry({
            q_values: frame.q_values,
            action_probs: frame.action_probs,
            entropy: frame.entropy,
            selected_action: frame.selected_action,
          });
        }
      } else if (frame.type === "error") {
        setError(frame.message ?? "Inference error");
        stop();
      }
    };

    ws.onerror = () => {
      setError("WebSocket connection failed");
      stop();
    };

    ws.onclose = () => {
      setPlaying(false);
      setLoading(false);
      wsRef.current = null;
    };
  }, [missionId, modelId, envId, speed, stop]);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext("2d");
    if (ctx) {
      drawCube(
        ctx,
        Array.from({ length: 6 }, (_, f) => Array(9).fill(f)),
        false,
      );
    }
  }, []);

  useEffect(() => () => { wsRef.current?.close(); }, []);

  return (
    <div className="bg-[#1e293b] border border-[rgba(20,184,166,0.15)] rounded-lg p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[rgba(255,255,255,0.05)] pb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-mono tracking-widest text-[#64748b] uppercase">
              AGENT.PLAY
            </span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#0f172a] text-[#14b8a6] border border-[rgba(20,184,166,0.2)]">
              {envId}
            </span>
            {playing && (
              <span className="inline-flex items-center gap-1 text-[10px] font-mono text-emerald-400 bg-emerald-500/10 px-1.5 py-0.5 rounded border border-emerald-500/20">
                LIVE
              </span>
            )}
          </div>
          <h3 className="text-xs font-semibold text-[#e2e8f0] tracking-wide mt-1">
            Rubik&apos;s Cube
          </h3>
        </div>

        <div className="flex items-center gap-4 text-xs font-mono">
          <div className="text-right">
            <span className="text-[10px] text-[#64748b] block uppercase">Heuristic</span>
            <span className="text-amber-400 font-semibold">{heuristic}</span>
          </div>
          <div className="text-right">
            <span className="text-[10px] text-[#64748b] block uppercase">Reward</span>
            <span className="text-teal-400 font-semibold">{reward.toFixed(1)}</span>
          </div>
          <div className="text-right">
            <span className="text-[10px] text-[#64748b] block uppercase">Scramble</span>
            <span className="text-[#94a3b8]">{scramble}</span>
          </div>
          <div className="text-right">
            <span className="text-[10px] text-[#64748b] block uppercase">Episode</span>
            <span className="text-[#94a3b8]">{episode}</span>
          </div>
        </div>
      </div>

      <div className="flex flex-col md:flex-row items-center justify-center gap-6 my-1">
        <canvas
          ref={canvasRef}
          width={CANVAS_W}
          height={CANVAS_H}
          className="rounded-lg shadow-inner bg-[#0f172a] border border-[rgba(20,184,166,0.12)]"
        />

        <div className="flex flex-col gap-3.5 w-full md:w-44 shrink-0">
          {error && (
            <div className="p-2.5 rounded bg-rose-500/10 border border-rose-500/20 text-rose-400 text-xs">
              {error}
            </div>
          )}
          {solved && (
            <div className="p-2.5 rounded bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs font-mono">
              SOLVED
            </div>
          )}

          <button
            onClick={playing ? stop : start}
            disabled={loading}
            className={`w-full py-2 px-3 rounded text-xs font-semibold transition-all flex items-center justify-center gap-1.5 ${
              playing
                ? "bg-rose-500/20 hover:bg-rose-500/30 text-rose-400 border border-rose-500/30"
                : "bg-teal-500 hover:bg-teal-400 text-[#0f172a] shadow-sm"
            } disabled:opacity-40`}
          >
            {loading ? "Connecting…" : playing ? "■ Stop" : "▶ Play"}
          </button>

          <div className="pt-2 border-t border-[rgba(255,255,255,0.05)] space-y-1.5">
            <div className="flex justify-between text-[10px] text-[#64748b]">
              <span>Playback Speed</span>
              <span className="font-mono text-[#94a3b8]">{speed} fps</span>
            </div>
            <input
              type="range"
              min={2}
              max={24}
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="w-full h-1 bg-[#0f172a] rounded-lg appearance-none cursor-pointer accent-teal-500"
            />
          </div>

          <div className="text-[10px] text-[#64748b] bg-[#0f172a]/50 p-2 rounded border border-[rgba(255,255,255,0.03)] space-y-0.5">
            <div className="flex justify-between">
              <span>Actions:</span>
              <span className="font-mono text-[#94a3b8]">12</span>
            </div>
            <div className="flex justify-between">
              <span>Step:</span>
              <span className="font-mono text-[#94a3b8]">{step}</span>
            </div>
          </div>
        </div>
      </div>

      <PolicyInspector telemetry={policyTelemetry} />
    </div>
  );
}
