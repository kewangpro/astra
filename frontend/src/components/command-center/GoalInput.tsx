"use client";

import { useState } from "react";
import { useCreateMission, useRunMission } from "@/lib/hooks/useMissions";
import { useRouter } from "next/navigation";

const MAX = 280;

const TASK_GROUPS: { label: string; options: { value: string; label: string }[] }[] = [
  {
    label: "Environment RL",
    options: [{ value: "rl", label: "PPO, DQN, A2C, SAC, TD3" }],
  },
  {
    label: "Reinforcement fine-tuning",
    options: [
      { value: "grpo", label: "GRPO" },
      { value: "dpo", label: "DPO" },
    ],
  },
  {
    label: "Agentic RL",
    options: [{ value: "agrpo", label: "Agent GRPO" }],
  },
  {
    label: "Supervised fine-tuning",
    options: [
      { value: "sft", label: "SFT" },
      { value: "mlx_lora", label: "SFT (local LoRA)" },
      { value: "distill", label: "distillation" },
      { value: "rft", label: "rejection sampling" },
      { value: "star", label: "STaR" },
    ],
  },
  {
    label: "Continued pre-training",
    options: [
      { value: "cpt", label: "CPT" },
      { value: "rpt", label: "RPT" },
    ],
  },
  {
    label: "On-policy distillation",
    options: [{ value: "opd", label: "OPD" }],
  },
  {
    label: "Calibrated decision",
    options: [{ value: "rlcd", label: "RLCD" }],
  },
  {
    label: "Prompt edit",
    options: [{ value: "prompt", label: "rule append" }],
  },
  {
    label: "Classical ML",
    options: [{ value: "ml", label: "random forest" }],
  },
  {
    label: "Retrieval",
    options: [
      { value: "embed", label: "embedding" },
      { value: "rerank", label: "reranker" },
    ],
  },
  {
    label: "Generative recommendation",
    options: [{ value: "hstu", label: "HSTU" }],
  },
  {
    label: "Time-series forecasting",
    options: [{ value: "lstm", label: "LSTM" }],
  },
];

export function GoalInput() {
  const [goal, setGoal] = useState("");
  const [taskType, setTaskType] = useState("auto");
  const [focused, setFocused] = useState(false);
  const router = useRouter();
  const create = useCreateMission();
  const run = useRunMission();

  const submit = async () => {
    if (!goal.trim()) return;
    const mission = await create.mutateAsync({
      goal: goal.trim(),
      taskType: taskType === "auto" ? undefined : taskType,
    });
    await run.mutateAsync(mission.id);
    router.push(`/missions/${mission.id}`);
  };

  const loading = create.isPending || run.isPending;
  const remaining = MAX - goal.length;

  return (
    <div
      className="rounded-lg transition-all duration-300"
      style={{
        background: "#1e293b",
        border: focused
          ? "1px solid rgba(20,184,166,0.5)"
          : "1px solid rgba(20,184,166,0.15)",
        boxShadow: focused
          ? "0 0 0 1px rgba(20,184,166,0.1), 0 0 40px rgba(20,184,166,0.05)"
          : "none",
      }}
    >
      {/* Terminal header bar */}
      <div className="flex items-center justify-between px-4 py-2 border-b border-[rgba(20,184,166,0.08)]">
        <span className="text-[10px] text-[#64748b] tracking-widest uppercase">
          mission.objective
        </span>
        <div className="flex items-center gap-1.5">
          <span className="text-[10px] text-[#64748b]">algorithm:</span>
          <select
            value={taskType}
            onChange={(e) => setTaskType(e.target.value)}
            className="bg-[#0f172a] text-[#14b8a6] text-[10px] px-2 py-0.5 rounded border border-[rgba(20,184,166,0.2)] focus:outline-none cursor-pointer"
          >
            <option value="auto">auto (detect)</option>
            {TASK_GROUPS.map((group) => (
              <optgroup key={group.label} label={group.label}>
                {group.options.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </div>
      </div>

      {/* Input area */}
      <div className="flex gap-3 px-4 py-4">
        <span
          className="text-[#14b8a6] text-sm mt-0.5 select-none shrink-0"
          style={{ opacity: focused ? 1 : 0.4 }}
        >
          &gt;_
        </span>
        <textarea
          value={goal}
          onChange={(e) => setGoal(e.target.value.slice(0, MAX))}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          placeholder="define training objective — name the product (or use_case: module) for fine-tunes; e.g. Ensemble DPO use_case: ensemble to 0.93 pass_rate"
          rows={2}
          className="flex-1 bg-transparent text-sm text-[#e2e8f0] placeholder-[#2d3748]
                     resize-none focus:outline-none leading-relaxed"
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit();
          }}
        />
      </div>

      {/* Footer */}
      <div className="flex items-center gap-3 px-4 py-2.5 border-t border-[rgba(20,184,166,0.08)]">
        <span
          className="text-[10px]"
          style={{ color: remaining < 40 ? "#f87171" : "#334155" }}
        >
          {remaining}
        </span>

        <div className="flex-1" />

        <span className="text-[10px] text-[#64748b] hidden sm:block">⌘↵ to launch</span>

        <button
          onClick={submit}
          disabled={loading || !goal.trim()}
          className="flex items-center gap-2 px-4 py-1.5 rounded text-xs font-semibold
                     transition-all duration-200 disabled:opacity-30 disabled:cursor-not-allowed"
          style={{
            background: goal.trim() && !loading ? "#14b8a6" : "rgba(20,184,166,0.1)",
            color: goal.trim() && !loading ? "#0f172a" : "#14b8a6",
            border: "1px solid rgba(20,184,166,0.3)",
          }}
        >
          {loading ? (
            <>
              <span className="w-3 h-3 border border-current border-t-transparent rounded-full animate-spin" />
              launching
            </>
          ) : (
            "launch mission"
          )}
        </button>
      </div>
    </div>
  );
}
