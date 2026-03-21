import React from "react";

import type { EnvironmentParamsState, TrafficContextState } from "./types";

export interface ControlPanelProps {
  environmentParams: EnvironmentParamsState;
  trafficContext: TrafficContextState;
  onEnvironmentParamsChange: (next: EnvironmentParamsState) => void;
  onTrafficContextChange: (next: TrafficContextState) => void;
}

const PEAK_OPTIONS = [
  { value: "morning_peak", label: "早高峰" },
  { value: "evening_peak", label: "晚高峰" },
  { value: "night_window", label: "夜间时段" },
  { value: "flat_period", label: "平峰时段" },
];

export function updateHotspotsForPeak(peakPeriod: string): string[] {
  if (peakPeriod === "morning_peak") {
    return ["通勤走廊", "北高架", "轨道枢纽"];
  }
  if (peakPeriod === "evening_peak") {
    return ["CBD 核心区", "滨江隧道", "商业环线"];
  }
  if (peakPeriod === "night_window") {
    return ["机场联络线", "物流环线", "客运枢纽"];
  }
  return ["城市主干道", "换乘中心", "环城快速路"];
}

function LabelRow({
  label,
  value,
}: {
  label: string;
  value: string;
}): JSX.Element {
  return (
    <div className="flex items-center justify-between text-sm text-slate-200">
      <span>{label}</span>
      <span className="font-mono text-cyan-300">{value}</span>
    </div>
  );
}

export function ControlPanel({
  environmentParams,
  trafficContext,
  onEnvironmentParamsChange,
  onTrafficContextChange,
}: ControlPanelProps): JSX.Element {
  return (
    <aside className="rounded-[24px] border border-slate-800 bg-slate-900/95 p-4">
      <div className="mb-4">
        <div className="text-xs uppercase tracking-[0.24em] text-cyan-300">情景参数</div>
        <h2 className="mt-1 text-lg font-semibold text-white">外部场景输入</h2>
        <p className="mt-2 text-sm leading-6 text-slate-400">
          调整关键扰动参数，观察短时交通流量预测结果的变化。
        </p>
      </div>

      <div className="space-y-4">
        <label className="block space-y-2">
          <LabelRow label="降雨量" value={`${environmentParams.rainfall_mm.toFixed(0)} mm`} />
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={environmentParams.rainfall_mm}
            onChange={(event) => {
              onEnvironmentParamsChange({
                ...environmentParams,
                rainfall_mm: Number(event.target.value),
              });
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-800 accent-cyan-400"
          />
        </label>

        <label className="block space-y-2">
          <LabelRow label="活动强度" value={environmentParams.large_event_density.toFixed(2)} />
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={environmentParams.large_event_density}
            onChange={(event) => {
              onEnvironmentParamsChange({
                ...environmentParams,
                large_event_density: Number(event.target.value),
              });
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-800 accent-emerald-400"
          />
        </label>

        <label className="block space-y-2">
          <LabelRow label="拥堵指数" value={trafficContext.congestion_index.toFixed(1)} />
          <input
            type="range"
            min={0}
            max={10}
            step={0.1}
            value={trafficContext.congestion_index}
            onChange={(event) => {
              onTrafficContextChange({
                ...trafficContext,
                congestion_index: Number(event.target.value),
              });
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-800 accent-orange-400"
          />
        </label>

        <label className="block space-y-2">
          <span className="text-sm text-slate-300">时段类型</span>
          <select
            value={trafficContext.peak_period}
            onChange={(event) => {
              const nextPeak = event.target.value;
              onTrafficContextChange({
                ...trafficContext,
                peak_period: nextPeak,
                hotspots: updateHotspotsForPeak(nextPeak),
              });
            }}
            className="w-full rounded-2xl border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none transition focus:border-cyan-400"
          >
            {PEAK_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </label>
      </div>
    </aside>
  );
}

export default ControlPanel;
