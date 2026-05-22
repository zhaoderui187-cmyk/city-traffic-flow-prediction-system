/**
 * @file 交通风险预警面板组件
 *
 * 根据 KPI 快照、空间热力图和交通上下文数据，自动计算综合风险评分，
 * 并展示风险等级（正常/关注/预警/严重）、处置建议和风险因子明细。
 *
 * 风险评分采用加权算法：
 * - 综合压力权重 42%
 * - 拥堵应力权重 22%
 * - 车速应力权重 18%
 * - 事件应力权重 10%
 * - 热点应力权重 8%
 */

import React from "react";

import type { KpiSnapshot, RiskAlertLevel, SpatialHeatmapCell, TrafficContextState } from "./types";

/** 风险预警面板组件的属性接口 */
export interface RiskAlertPanelProps {
  /** KPI 指标快照（可选） */
  kpiSnapshot?: KpiSnapshot | null;
  /** 空间热力图数据（可选） */
  heatmap?: SpatialHeatmapCell[];
  /** 交通运行状态上下文 */
  trafficContext: TrafficContextState;
  /** 是否正在加载中 */
  isLoading?: boolean;
}

/** 风险预警汇总信息内部接口 */
interface RiskAlertSummary {
  /** 风险等级 */
  level: RiskAlertLevel;
  /** 等级显示标签 */
  label: string;
  /** 综合风险评分（0-1） */
  riskScore: number;
  /** Top 5 热点节点的平均热点分 */
  topHotspotAverage: number;
  /** 触发风险的原因描述列表 */
  reasons: string[];
  /** 建议处置措施 */
  action: string;
  /** 等级徽章的 CSS 类名 */
  badgeClassName: string;
  /** 面板背景的 CSS 类名 */
  panelClassName: string;
}

/** 各风险等级的预配置样式和处置建议 */
const LEVEL_CONFIG: Record<
  RiskAlertLevel,
  Pick<RiskAlertSummary, "label" | "action" | "badgeClassName" | "panelClassName">
> = {
  normal: {
    label: "正常",
    action: "保持常规监测，维持当前信号配时和诱导策略。",
    badgeClassName: "border-emerald-200 bg-emerald-50 text-emerald-700",
    panelClassName: "border-emerald-200 bg-emerald-50",
  },
  watch: {
    label: "关注",
    action: "关注核心节点流量变化，提前准备分流诱导和路口排队处置。",
    badgeClassName: "border-sky-200 bg-sky-50 text-sky-700",
    panelClassName: "border-sky-200 bg-sky-50",
  },
  warning: {
    label: "预警",
    action: "建议启动重点路段巡查，调整主方向绿信比并发布绕行提示。",
    badgeClassName: "border-amber-200 bg-amber-50 text-amber-700",
    panelClassName: "border-amber-200 bg-amber-50",
  },
  critical: {
    label: "严重",
    action: "建议启动高等级响应，联动信号优化、支路控流和现场疏导。",
    badgeClassName: "border-rose-200 bg-rose-50 text-rose-700",
    panelClassName: "border-rose-200 bg-rose-50",
  },
};

/**
 * 安全获取有限数值，非有限数时返回回退默认值
 * @param value - 待检查的数值
 * @param fallback - 回退默认值
 * @returns 有限数值或回退值
 */
function finiteNumber(value: number | undefined, fallback: number): number {
  return Number.isFinite(value) ? Number(value) : fallback;
}

/**
 * 将数值限制在 [0, 1] 范围内
 * @param value - 输入数值
 * @returns 钳制后的数值
 */
function clamp01(value: number): number {
  return Math.max(0, Math.min(value, 1));
}

/**
 * 计算数值数组的算术平均值
 * @param values - 数值数组
 * @returns 平均值，空数组返回 0
 */
function average(values: number[]): number {
  if (values.length === 0) {
    return 0;
  }
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/**
 * 构建风险预警汇总信息
 *
 * 综合多个维度的交通数据计算风险评分和等级：
 * 1. 提取综合压力、车速、事件数、热点分等原始指标
 * 2. 分别归一化为各维度应力值
 * 3. 按权重加权求和得到综合风险评分
 * 4. 根据阈值判定风险等级并生成原因描述
 *
 * @param kpiSnapshot - KPI 快照数据
 * @param heatmap - 空间热力图数据
 * @param trafficContext - 交通上下文状态
 * @returns 风险预警汇总对象
 */
function buildRiskAlert(
  kpiSnapshot: KpiSnapshot | null | undefined,
  heatmap: SpatialHeatmapCell[],
  trafficContext: TrafficContextState,
): RiskAlertSummary {
  const pressureScore = clamp01(finiteNumber(kpiSnapshot?.pressure_score, trafficContext.congestion_index / 10));
  const avgSpeed = finiteNumber(kpiSnapshot?.avg_speed_kmh, trafficContext.avg_speed_kmh);
  const incidentCount = finiteNumber(trafficContext.incident_count, 0);
  const congestionStress = clamp01(trafficContext.congestion_index / 10);
  const speedStress = clamp01((32 - avgSpeed) / 18);
  const incidentStress = clamp01(incidentCount / 3);
  const topHotspotScores = heatmap
    .map((cell) => cell.hotspot_score)
    .sort((left, right) => right - left)
    .slice(0, 5);
  const topHotspotAverage = average(topHotspotScores);
  const hotspotStress = clamp01((topHotspotAverage - 0.9) / 0.7);
  const riskScore = clamp01(
    0.42 * pressureScore
      + 0.22 * congestionStress
      + 0.18 * speedStress
      + 0.10 * incidentStress
      + 0.08 * hotspotStress,
  );

  const reasons: string[] = [];
  let level: RiskAlertLevel = "normal";

  if (riskScore >= 0.72 || (pressureScore >= 0.78 && avgSpeed < 18) || incidentCount >= 4) {
    level = "critical";
  } else if (riskScore >= 0.56) {
    level = "warning";
  } else if (riskScore >= 0.38) {
    level = "watch";
  }

  reasons.push(`综合风险 ${(riskScore * 100).toFixed(0)}%`);
  if (pressureScore >= 0.38) {
    reasons.push(`综合压力 ${(pressureScore * 100).toFixed(0)}%`);
  }
  if (topHotspotAverage >= 0.95) {
    reasons.push(`Top5 热点均值 ${topHotspotAverage.toFixed(2)}`);
  }
  if (avgSpeed < 30) {
    reasons.push(`平均车速 ${avgSpeed.toFixed(1)} 公里/小时`);
  }
  if (incidentCount >= 1) {
    reasons.push(`事件数量 ${incidentCount.toFixed(0)} 起`);
  }

  return {
    level,
    riskScore,
    topHotspotAverage,
    reasons,
    ...LEVEL_CONFIG[level],
  };
}

/**
 * 交通风险预警面板组件
 *
 * 渲染风险等级徽章、处置建议、核心风险指标（综合风险/场景压力/热点均值）
 * 以及触发风险的原因标签列表。
 */
export function RiskAlertPanel({
  kpiSnapshot,
  heatmap = [],
  trafficContext,
  isLoading = false,
}: RiskAlertPanelProps): JSX.Element {
  /** 计算风险预警汇总 */
  const alert = buildRiskAlert(kpiSnapshot, heatmap, trafficContext);
  /** 提取场景压力评分用于面板展示 */
  const pressureScore = finiteNumber(kpiSnapshot?.pressure_score, trafficContext.congestion_index / 10);

  return (
    <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-amber-600">风险预警</div>
          <h2 className="mt-1 text-lg font-semibold text-slate-900">交通风险预警面板</h2>
        </div>
        <div className={`rounded-full border px-3 py-1 text-xs ${alert.badgeClassName}`}>
          {isLoading ? "计算中" : alert.label}
        </div>
      </div>

      <div className={`rounded-2xl border px-4 py-4 ${alert.panelClassName}`}>
        <div className="text-sm font-medium text-slate-800">处置建议</div>
        <div className="mt-2 text-sm leading-6 text-slate-700">{isLoading ? "正在刷新预警状态。" : alert.action}</div>
      </div>

      <div className="mt-3 grid gap-2 sm:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-3 py-3">
          <div className="text-xs text-slate-500">综合风险</div>
          <div className="mt-1 text-lg font-semibold text-slate-900">{(alert.riskScore * 100).toFixed(0)}%</div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-3 py-3">
          <div className="text-xs text-slate-500">场景压力</div>
          <div className="mt-1 text-lg font-semibold text-slate-900">{(pressureScore * 100).toFixed(0)}%</div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-3 py-3">
          <div className="text-xs text-slate-500">热点均值</div>
          <div className="mt-1 text-lg font-semibold text-slate-900">{alert.topHotspotAverage.toFixed(2)}</div>
        </div>
      </div>

      <div className="mt-3 flex flex-wrap gap-2">
        {alert.reasons.map((reason) => (
          <span key={reason} className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-600">
            {reason}
          </span>
        ))}
      </div>
    </section>
  );
}

export default RiskAlertPanel;
