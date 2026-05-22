/**
 * @file 外部场景控制面板组件
 *
 * 提供交互式控件供用户调整交通情景参数，包括：
 * - 降雨量滑块（0-100 mm）
 * - 大型活动强度滑块（0-1）
 * - 拥堵指数滑块（0-10）
 * - 平均车速滑块（5-80 km/h）
 * - 排队长度滑块（0-800 辆）
 * - 交叉口饱和度滑块（0.6-2.0）
 * - 事故数量滑块（0-10 起）
 * - 时段类型下拉选择（早高峰/晚高峰/夜间/平峰）
 *
 * 参数变化会触发父组件重新发起预测请求，实现在线情景推演。
 */

import React from "react";

import type { EnvironmentParamsState, TrafficContextState } from "./types";

/** 控制面板组件的属性接口 */
export interface ControlPanelProps {
  /** 当前环境参数状态 */
  environmentParams: EnvironmentParamsState;
  /** 当前交通上下文状态 */
  trafficContext: TrafficContextState;
  /** 环境参数变更回调 */
  onEnvironmentParamsChange: (next: EnvironmentParamsState) => void;
  /** 交通上下文变更回调 */
  onTrafficContextChange: (next: TrafficContextState) => void;
}

/** 时段类型下拉选项配置 */
const PEAK_OPTIONS = [
  { value: "morning_peak", label: "早高峰" },
  { value: "evening_peak", label: "晚高峰" },
  { value: "night_window", label: "夜间时段" },
  { value: "flat_period", label: "平峰时段" },
];

/**
 * 根据当前时段类型更新交通热点区域列表
 *
 * 不同时段对应不同的典型拥堵区域，用于模拟真实交通场景。
 * @param peakPeriod - 时段类型标识符
 * @returns 对应时段的热点区域名称数组
 */
export function updateHotspotsForPeak(peakPeriod: string): string[] {
  if (peakPeriod === "morning_peak") {
    return ["通勤走廊", "北高架", "轨道枢纽"];
  }
  if (peakPeriod === "evening_peak") {
    return ["商务核心区", "滨江隧道", "商业环线"];
  }
  if (peakPeriod === "night_window") {
    return ["机场联络线", "物流环线", "客运枢纽"];
  }
  return ["城市主干道", "换乘中心", "环城快速路"];
}

/**
 * 标签-数值行组件
 *
 * 在滑块控件上方显示参数名称和当前值，左右对齐。
 * @param label - 参数标签
 * @param value - 当前值的格式化字符串
 */
function LabelRow({
  label,
  value,
}: {
  label: string;
  value: string;
}): JSX.Element {
  return (
    <div className="flex items-center justify-between text-sm text-slate-700">
      <span>{label}</span>
      <span className="font-mono text-sky-700">{value}</span>
    </div>
  );
}

/**
 * 外部场景控制面板组件
 *
 * 渲染降雨量、活动强度、拥堵指数三个滑块和时段类型下拉框。
 * 用户调整参数后，通过回调通知父组件更新状态并触发重新预测。
 */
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
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-sky-500"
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
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-emerald-500"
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
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-amber-500"
          />
        </label>

        <label className="block space-y-2">
          <LabelRow label="平均车速" value={`${trafficContext.avg_speed_kmh.toFixed(0)} km/h`} />
          <input
            type="range"
            min={5}
            max={250}
            step={1}
            value={trafficContext.avg_speed_kmh}
            onChange={(event) => {
              onTrafficContextChange({
                ...trafficContext,
                avg_speed_kmh: Number(event.target.value),
              });
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-orange-500"
          />
        </label>

        <label className="block space-y-2">
          <LabelRow label="排队长度" value={`${trafficContext.queue_length.toFixed(0)} 辆`} />
          <input
            type="range"
            min={0}
            max={800}
            step={10}
            value={trafficContext.queue_length}
            onChange={(event) => {
              onTrafficContextChange({
                ...trafficContext,
                queue_length: Number(event.target.value),
              });
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-rose-500"
          />
        </label>

        <label className="block space-y-2">
          <LabelRow label="交叉口饱和度" value={trafficContext.intersection_saturation.toFixed(2)} />
          <input
            type="range"
            min={0.6}
            max={2.0}
            step={0.01}
            value={trafficContext.intersection_saturation}
            onChange={(event) => {
              onTrafficContextChange({
                ...trafficContext,
                intersection_saturation: Number(event.target.value),
              });
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-violet-500"
          />
        </label>

        <label className="block space-y-2">
          <LabelRow label="事故数量" value={`${trafficContext.incident_count} 起`} />
          <input
            type="range"
            min={0}
            max={10}
            step={1}
            value={trafficContext.incident_count}
            onChange={(event) => {
              onTrafficContextChange({
                ...trafficContext,
                incident_count: Number(event.target.value),
              });
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-red-600"
          />
        </label>

        <label className="block space-y-2">
          <span className="text-sm text-slate-700">时段类型</span>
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
            className="w-full rounded-2xl border border-slate-200 bg-white px-3 py-2 text-slate-800 outline-none transition focus:border-sky-400"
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
