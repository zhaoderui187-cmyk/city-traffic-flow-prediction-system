import React from "react";

import type { KpiSnapshot, RiskAlertLevel, SpatialHeatmapCell, TrafficContextState } from "./types";

export interface RiskAlertPanelProps {
  kpiSnapshot?: KpiSnapshot | null;
  heatmap?: SpatialHeatmapCell[];
  trafficContext: TrafficContextState;
  isLoading?: boolean;
}

interface RiskAlertSummary {
  level: RiskAlertLevel;
  label: string;
  reasons: string[];
  action: string;
  badgeClassName: string;
  panelClassName: string;
}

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

function finiteNumber(value: number | undefined, fallback: number): number {
  return Number.isFinite(value) ? Number(value) : fallback;
}

function buildRiskAlert(
  kpiSnapshot: KpiSnapshot | null | undefined,
  heatmap: SpatialHeatmapCell[],
  trafficContext: TrafficContextState,
): RiskAlertSummary {
  const pressureScore = finiteNumber(kpiSnapshot?.pressure_score, trafficContext.congestion_index / 10);
  const avgSpeed = finiteNumber(kpiSnapshot?.avg_speed_kmh, trafficContext.avg_speed_kmh);
  const incidentCount = finiteNumber(trafficContext.incident_count, 0);
  const maxHotspotScore = heatmap.reduce((maxScore, cell) => Math.max(maxScore, cell.hotspot_score), 0);

  const reasons: string[] = [];
  let level: RiskAlertLevel = "normal";

  if (pressureScore >= 0.78 || maxHotspotScore >= 1.4 || avgSpeed < 18 || incidentCount >= 3) {
    level = "critical";
  } else if (pressureScore >= 0.62 || maxHotspotScore >= 1.15 || avgSpeed < 24 || incidentCount >= 2) {
    level = "warning";
  } else if (pressureScore >= 0.45 || maxHotspotScore >= 0.95 || avgSpeed < 30 || incidentCount >= 1) {
    level = "watch";
  }

  if (pressureScore >= 0.45) {
    reasons.push(`综合压力 ${(pressureScore * 100).toFixed(0)}%`);
  }
  if (maxHotspotScore >= 0.95) {
    reasons.push(`最高热点分 ${maxHotspotScore.toFixed(2)}`);
  }
  if (avgSpeed < 30) {
    reasons.push(`平均车速 ${avgSpeed.toFixed(1)} 公里/小时`);
  }
  if (incidentCount >= 1) {
    reasons.push(`事件数量 ${incidentCount.toFixed(0)} 起`);
  }
  if (reasons.length === 0) {
    reasons.push("关键指标处于可控区间");
  }

  return {
    level,
    reasons,
    ...LEVEL_CONFIG[level],
  };
}

export function RiskAlertPanel({
  kpiSnapshot,
  heatmap = [],
  trafficContext,
  isLoading = false,
}: RiskAlertPanelProps): JSX.Element {
  const alert = buildRiskAlert(kpiSnapshot, heatmap, trafficContext);
  const pressureScore = finiteNumber(kpiSnapshot?.pressure_score, trafficContext.congestion_index / 10);
  const avgSpeed = finiteNumber(kpiSnapshot?.avg_speed_kmh, trafficContext.avg_speed_kmh);
  const maxHotspotScore = heatmap.reduce((maxScore, cell) => Math.max(maxScore, cell.hotspot_score), 0);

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
          <div className="text-xs text-slate-500">综合压力</div>
          <div className="mt-1 text-lg font-semibold text-slate-900">{(pressureScore * 100).toFixed(0)}%</div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-3 py-3">
          <div className="text-xs text-slate-500">最高热点</div>
          <div className="mt-1 text-lg font-semibold text-slate-900">{maxHotspotScore.toFixed(2)}</div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-slate-50 px-3 py-3">
          <div className="text-xs text-slate-500">平均车速</div>
          <div className="mt-1 text-lg font-semibold text-slate-900">{avgSpeed.toFixed(1)}</div>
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
