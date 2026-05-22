/**
 * @file 交通流量关键绩效指标面板组件
 *
 * 以卡片网格形式展示交通流量预测的核心结果指标，包括：
 * - 预测流量、观测参考、优化后流量三张主卡片
 * - 基准预测、辅助车速、估算碳排、同比/环比等辅助指标标签
 * - 加载状态和缓存命中状态指示
 */

import React from "react";

import type { KpiSnapshot } from "./types";

/** KPI 面板组件的属性接口 */
export interface KPIBoardProps {
  /** KPI 指标快照（可选） */
  kpiSnapshot?: KpiSnapshot | null;
  /** 最新一个时间步的基准预测值 */
  latestPrediction?: number;
  /** 最新一个时间步的实际观测值 */
  latestActual?: number;
  /** 最新一个时间步的 AI 优化预测值 */
  latestOptimized?: number;
  /** 是否正在加载中 */
  isLoading?: boolean;
  /** 是否命中缓存（从缓存返回结果而非实时计算） */
  cacheHit?: boolean;
}

/**
 * 格式化数值为指定小数位的字符串
 *
 * 若数值不是有限数则返回 "--" 占位符。
 * @param value - 待格式化的数值
 * @param digits - 小数位数，默认 1
 * @returns 格式化后的字符串
 */
function formatNumber(value: number | undefined, digits = 1): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

/**
 * 格式化变化率为带正负号的百分比字符串
 * @param value - 变化率数值（如 5.3 表示 +5.3%）
 * @returns 格式化后的百分比字符串
 */
function formatRate(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) {
    return "--";
  }
  return `${value >= 0 ? "+" : ""}${Number(value).toFixed(1)}%`;
}

/**
 * 单个指标卡片组件
 *
 * 在 KPI 面板中展示单个关键指标，包含标签、数值和单位。
 * @param label - 指标名称
 * @param value - 格式化后的指标值
 * @param unit - 计量单位
 * @param accent - 卡片边框的 Tailwind CSS 颜色类名
 */
function MetricCard({
  label,
  value,
  unit,
  accent,
}: {
  label: string;
  value: string;
  unit: string;
  accent: string;
}): JSX.Element {
  return (
    <div className={`rounded-2xl border ${accent} bg-white px-4 py-4 shadow-sm`}>
      <div className="text-[11px] tracking-[0.22em] text-slate-500">{label}</div>
      <div className="mt-2 flex items-end gap-2">
        <div className="text-2xl font-semibold text-slate-900">{value}</div>
        <div className="pb-1 text-sm text-slate-500">{unit}</div>
      </div>
    </div>
  );
}

/**
 * 交通流量关键绩效指标面板组件
 *
 * 渲染预测流量、观测参考、优化后流量三张主指标卡片，
 * 以及基准预测、辅助车速、碳排放、同比/环比等辅助标签。
 * 加载中显示"计算中"状态，缓存命中时显示"缓存结果"。
 */
export function KPIBoard({
  kpiSnapshot,
  latestPrediction,
  latestActual,
  latestOptimized,
  isLoading = false,
  cacheHit = false,
}: KPIBoardProps): JSX.Element {
  return (
    <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-sky-600">核心指标</div>
          <h2 className="mt-1 text-lg font-semibold text-slate-900">交通流量关键结果</h2>
        </div>
        <div className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-500">
          {isLoading ? "计算中" : cacheHit ? "缓存结果" : "实时结果"}
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        <MetricCard
          label="预测流量"
          value={formatNumber(kpiSnapshot?.veh_per_hour, 1)}
          unit="辆/小时"
          accent="border-sky-200"
        />
        <MetricCard
          label="观测参考"
          value={formatNumber(kpiSnapshot?.actual_veh_per_hour, 1)}
          unit="辆/小时"
          accent="border-slate-200"
        />
        <MetricCard
          label="优化后流量"
          value={formatNumber(latestOptimized, 1)}
          unit="辆/小时"
          accent="border-emerald-200"
        />
      </div>

      <div className="mt-3 flex flex-wrap gap-2 text-sm text-slate-600">
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          基准预测：{formatNumber(latestPrediction, 1)} 辆/小时
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          辅助车速：{formatNumber(kpiSnapshot?.avg_speed_kmh, 1)} 公里/小时
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          估算碳排：{formatNumber(kpiSnapshot?.carbon_emission_kg_per_h, 1)} 千克/小时
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          同比：{formatRate(kpiSnapshot?.yoy_rate)}
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          环比：{formatRate(kpiSnapshot?.mom_rate)}
        </span>
      </div>
    </section>
  );
}

export default KPIBoard;
