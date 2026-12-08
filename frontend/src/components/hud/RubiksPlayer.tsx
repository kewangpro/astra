"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { PolicyInspector, PolicyTelemetry } from "./PolicyInspector";
import { policyPlayUrl } from "@/lib/playWs";
import {
  RubiksCube3D,
  RubiksCubeNet,
  MOVE_NAMES,
  rubiksMoveBudgetMs,
} from "./RubiksCube3D";
import type { CubeTurn } from "./RubiksCube3D";

const SOLVED_FACES: number[][] = Array.from({ length: 6 }, (_, f) => Array(9).fill(f));

interface Frame {
  type: "frame" | "episode_end" | "error";
  grid?: number[];
  faces?: number[][];
  prev_faces?: number[][];
  move?: number;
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

interface Props {
  missionId?: string;
  modelId?: string;
  envId?: string;
}

export function RubiksPlayer({ missionId, modelId, envId = "RubiksCube-v0" }: Props) {
  const wsRef = useRef<WebSocket | null>(null);
  const turnSeq = useRef(0);
  const queueRef = useRef<Frame[]>([]);
  const busyRef = useRef(false);
  const playSpeedRef = useRef(6);
  const genRef = useRef(0);

  const [faces, setFaces] = useState<number[][]>(SOLVED_FACES);
  const [turn, setTurn] = useState<CubeTurn | null>(null);
  const [lastMove, setLastMove] = useState("");
  const [playSpeed, setPlaySpeed] = useState(6);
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
  const [viewResetToken, setViewResetToken] = useState(0);

  // Long enough that camera → pause → layer turn is visible; queue absorbs WS fps.
  const turnMs = Math.min(450, Math.max(220, Math.round(850 / playSpeed)));
  const SOLVED_HOLD_MS = 1200;

  const applyHud = useCallback((frame: Frame) => {
    const isSolved = Boolean(frame.solved) || Boolean(frame.done && frame.heuristic === 0);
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
  }, []);

  const drainQueue = useCallback(() => {
    if (busyRef.current) return;
    const frame = queueRef.current.shift();
    if (!frame) return;

    const gen = genRef.current;
    busyRef.current = true;
    const nextFaces =
      frame.faces ??
      (frame.grid && frame.grid.length >= 54 ? facesFromGrid(frame.grid) : []);
    const hasTurn =
      frame.prev_faces?.length === 6 && typeof frame.move === "number";

    applyHud(frame);

    const isSolved =
      Boolean(frame.solved) || Boolean(frame.done && frame.heuristic === 0);

    const afterMove = () => {
      if (gen !== genRef.current) return;
      if (isSolved) {
        setViewResetToken((n) => n + 1);
        window.setTimeout(() => {
          if (gen !== genRef.current) return;
          busyRef.current = false;
          drainQueue();
        }, SOLVED_HOLD_MS);
      } else {
        busyRef.current = false;
        drainQueue();
      }
    };

    if (hasTurn) {
      const from = frame.prev_faces as number[][];
      // Keep stickers on the pre-move pose until the 3D sequence finishes.
      setFaces(from);
      setTurn({ id: ++turnSeq.current, move: frame.move as number, from });
      setLastMove(MOVE_NAMES[frame.move as number] ?? frame.selected_action ?? "");
      const budget = rubiksMoveBudgetMs(
        Math.min(450, Math.max(220, Math.round(850 / playSpeedRef.current))),
      );
      window.setTimeout(() => {
        if (gen !== genRef.current) return;
        if (nextFaces.length === 6) setFaces(nextFaces);
        setTurn(null);
        afterMove();
      }, budget);
    } else {
      if (nextFaces.length === 6) setFaces(nextFaces);
      setTurn(null);
      setLastMove(frame.selected_action ?? "");
      if (isSolved) {
        afterMove();
      } else {
        busyRef.current = false;
        // Brief beat so non-move frames don't flash past.
        window.setTimeout(() => {
          if (gen !== genRef.current) return;
          drainQueue();
        }, 40);
      }
    }
  }, [applyHud]);

  const stop = useCallback(() => {
    genRef.current += 1;
    wsRef.current?.close();
    wsRef.current = null;
    queueRef.current = [];
    busyRef.current = false;
    setTurn(null);
    setPlaying(false);
    setLoading(false);
  }, []);

  const start = useCallback(() => {
    if (wsRef.current) return;
    setError(null);
    setLoading(true);
    setPlaySpeed(speed);
    playSpeedRef.current = speed;
    queueRef.current = [];
    busyRef.current = false;

    const ws = new WebSocket(policyPlayUrl({ modelId, missionId }, envId, speed));
    wsRef.current = ws;

    ws.onopen = () => {
      setPlaying(true);
      setLoading(false);
    };

    ws.onmessage = (e) => {
      const frame: Frame = JSON.parse(e.data as string);
      if (frame.type === "frame") {
        queueRef.current.push(frame);
        drainQueue();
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
  }, [missionId, modelId, envId, speed, stop, drainQueue]);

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
        <RubiksCube3D
          faces={faces}
          turn={turn}
          turnMs={turnMs}
          viewResetToken={viewResetToken}
        />
        {/* Sync with 3D: during a turn the 3D shows prev faces while the layer rotates. */}
        <RubiksCubeNet faces={turn?.from ?? faces} />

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
              <span>Move:</span>
              <span className="font-mono text-[#94a3b8]">{lastMove || "–"}</span>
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
