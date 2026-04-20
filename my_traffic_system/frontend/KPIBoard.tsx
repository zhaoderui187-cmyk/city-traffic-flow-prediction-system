import React from "react";

import type { KpiSnapshot } from "./types";

export interface KPIBoardProps {
  kpiSnapshot?: KpiSnapshot | null;
  latestPrediction?: number;
  latestActual?: number;
  latestOptimized?: number;
  isLoading?: boolean;
  cacheHit?: boolean;
}

function formatNumber(value: number | undefined, digits = 1): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

function formatRate(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) {
    return "--";
  }
  return `${value >= 0 ? "+" : ""}${Number(value).toFixed(1)}%`;
}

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
          unit="Veh/h"
          accent="border-sky-200"
        />
        <MetricCard
          label="观测参考"
          value={formatNumber(kpiSnapshot?.actual_veh_per_hour, 1)}
          unit="Veh/h"
          accent="border-slate-200"
        />
        <MetricCard
          label="优化后流量"
          value={formatNumber(latestOptimized, 1)}
          unit="Veh/h"
          accent="border-emerald-200"
        />
      </div>

      <div className="mt-3 flex flex-wrap gap-2 text-sm text-slate-600">
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          基准预测：{formatNumber(latestPrediction, 1)} Veh/h
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          辅助车速：{formatNumber(kpiSnapshot?.avg_speed_kmh, 1)} km/h
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          估算碳排：{formatNumber(kpiSnapshot?.carbon_emission_kg_per_h, 1)} kg/h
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
