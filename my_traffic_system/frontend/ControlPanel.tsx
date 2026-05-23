/** @file 外部场景控制面板 — 提供滑块/下拉控件调整交通情景参数 */

import React from "react";
import type { EnvironmentParamsState, TrafficContextState } from "./types";

export interface ControlPanelProps {
  environmentParams: EnvironmentParamsState;
  trafficContext: TrafficContextState;
  onEnvironmentParamsChange: (next: EnvironmentParamsState) => void;
  onTrafficContextChange: (next: TrafficContextState) => void;
}

/** 时段选项 */
const PEAK_OPTIONS = [
  { value: "morning_peak", label: "早高峰" },
  { value: "evening_peak", label: "晚高峰" },
  { value: "night_window", label: "夜间时段" },
  { value: "flat_period", label: "平峰时段" },
];

/** 根据时段返回对应的热点区域列表 */
export function updateHotspotsForPeak(peakPeriod: string): string[] {
  if (peakPeriod === "morning_peak") return ["通勤走廊", "北高架", "轨道枢纽"];
  if (peakPeriod === "evening_peak") return ["商务核心区", "滨江隧道", "商业环线"];
  if (peakPeriod === "night_window") return ["机场联络线", "物流环线", "客运枢纽"];
  return ["城市主干道", "换乘中心", "环城快速路"];
}

/** 标签-数值行，左右对齐显示参数名和当前值 */
function LabelRow({ label, value }: { label: string; value: string }): JSX.Element {
  return (
    <div className="flex items-center justify-between text-sm text-slate-700">
      <span>{label}</span>
      <span className="font-mono text-sky-700">{value}</span>
    </div>
  );
}

/** 控制面板组件：渲染 7 个滑块 + 1 个时段下拉框 */
export function ControlPanel({
  environmentParams,
  trafficContext,
  onEnvironmentParamsChange,
  onTrafficContextChange,
}: ControlPanelProps): JSX.Element {
  return (
    <aside className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-4">
        <div className="text-xs uppercase tracking-[0.24em] text-sky-600">情景参数</div>
        <h2 className="mt-1 text-lg font-semibold text-slate-900">外部场景输入</h2>
        <p className="mt-2 text-sm leading-6 text-slate-500">
          调整关键扰动参数，观察短时交通流量预测结果的变化。
        </p>
      </div>

      <div className="space-y-4">
        {/* 降雨量 */}
        <label className="block space-y-2">
          <LabelRow label="降雨量（R 14%）" value={`${environmentParams.rainfall_mm.toFixed(0)} mm`} />
          <input
            type="range" min={0} max={100} step={1}
            value={environmentParams.rainfall_mm}
            onChange={(e) => onEnvironmentParamsChange({ ...environmentParams, rainfall_mm: Number(e.target.value) })}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-sky-500"
          />
        </label>

        {/* 活动强度 */}
        <label className="block space-y-2">
          <LabelRow label="活动强度（E 20%）" value={environmentParams.large_event_density.toFixed(2)} />
          <input
            type="range" min={0} max={1} step={0.01}
            value={environmentParams.large_event_density}
            onChange={(e) => onEnvironmentParamsChange({ ...environmentParams, large_event_density: Number(e.target.value) })}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-emerald-500"
          />
        </label>

        {/* 拥堵指数 */}
        <label className="block space-y-2">
          <LabelRow label="拥堵指数（C 24%）" value={trafficContext.congestion_index.toFixed(1)} />
          <input
            type="range" min={0} max={10} step={0.1}
            value={trafficContext.congestion_index}
            onChange={(e) => onTrafficContextChange({ ...trafficContext, congestion_index: Number(e.target.value) })}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-amber-500"
          />
        </label>

        {/* 平均车速 */}
        <label className="block space-y-2">
          <LabelRow label="平均车速（V 10%）" value={`${trafficContext.avg_speed_kmh.toFixed(0)} km/h`} />
          <input
            type="range" min={5} max={250} step={1}
            value={trafficContext.avg_speed_kmh}
            onChange={(e) => onTrafficContextChange({ ...trafficContext, avg_speed_kmh: Number(e.target.value) })}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-orange-500"
          />
        </label>

        {/* 排队长度 */}
        <label className="block space-y-2">
          <LabelRow label="排队长度（Q 14%）" value={`${trafficContext.queue_length.toFixed(0)} 辆`} />
          <input
            type="range" min={0} max={800} step={10}
            value={trafficContext.queue_length}
            onChange={(e) => onTrafficContextChange({ ...trafficContext, queue_length: Number(e.target.value) })}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-rose-500"
          />
        </label>

        {/* 交叉口饱和度 */}
        <label className="block space-y-2">
          <LabelRow label="交叉口饱和度（S 12%）" value={trafficContext.intersection_saturation.toFixed(2)} />
          <input
            type="range" min={0.6} max={2.0} step={0.01}
            value={trafficContext.intersection_saturation}
            onChange={(e) => onTrafficContextChange({ ...trafficContext, intersection_saturation: Number(e.target.value) })}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-violet-500"
          />
        </label>

        {/* 事故数量 */}
        <label className="block space-y-2">
          <LabelRow label="事故数量（I 6%）" value={`${trafficContext.incident_count} 起`} />
          <input
            type="range" min={0} max={10} step={1}
            value={trafficContext.incident_count}
            onChange={(e) => onTrafficContextChange({ ...trafficContext, incident_count: Number(e.target.value) })}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-red-600"
          />
        </label>

        {/* 时段类型 */}
        <label className="block space-y-2">
          <span className="text-sm text-slate-700">时段类型（热点应力）</span>
          <select
            value={trafficContext.peak_period}
            onChange={(e) => {
              const nextPeak = e.target.value;
              onTrafficContextChange({
                ...trafficContext,
                peak_period: nextPeak,
                hotspots: updateHotspotsForPeak(nextPeak),
              });
            }}
            className="w-full rounded-2xl border border-slate-200 bg-white px-3 py-2 text-slate-800 outline-none transition focus:border-sky-400"
          >
            {PEAK_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>{opt.label}</option>
            ))}
          </select>
        </label>
      </div>
    </aside>
  );
}

export default ControlPanel;
