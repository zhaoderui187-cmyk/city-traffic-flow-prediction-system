import React from "react";

import type { ModelMetricsSummary } from "./types";

export interface ModelMetricsPanelProps {
  metrics?: ModelMetricsSummary | null;
}

const METRICS_NOTE = "说明：结果按测试集聚合，已降低零值附近 MAPE 波动的影响。";

function formatMetric(value: number | null | undefined, digits = 3): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

function formatPercent(value: number | null | undefined): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function MetricChip({
  label,
  value,
}: {
  label: string;
  value: string;
}): JSX.Element {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
      <div className="text-[11px] tracking-[0.22em] text-slate-500">{label}</div>
      <div className="mt-2 text-lg font-semibold text-slate-900">{value}</div>
    </div>
  );
}

export function ModelMetricsPanel({
  metrics,
}: ModelMetricsPanelProps): JSX.Element | null {
  if (!metrics) {
    return null;
  }

  const metricsNote = metrics.note?.trim() ? METRICS_NOTE : "";

  return (
    <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3">
        <div className="text-xs uppercase tracking-[0.24em] text-violet-600">模型评估指标</div>
        <h2 className="mt-1 text-lg font-semibold text-slate-900">测试集评估结果</h2>
        <p className="mt-1 text-sm text-slate-500">
          展示当前部署模型在测试集上的真实评估结果，默认采用掩码指标避免零值导致的 MAPE 异常。
        </p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <MetricChip label="平均 MAE" value={formatMetric(metrics.averages.masked_mae, 3)} />
        <MetricChip label="平均 RMSE" value={formatMetric(metrics.averages.masked_rmse, 3)} />
        <MetricChip label="平均 MAPE" value={formatPercent(metrics.averages.masked_mape)} />
        <MetricChip label="平均 R²" value={formatMetric(metrics.averages.r2, 4)} />
        <MetricChip label="平均 EVAR" value={formatMetric(metrics.averages.evar, 4)} />
      </div>

      <div className="mt-3 flex flex-wrap gap-2 text-sm text-slate-600">
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          评估步长：{metrics.num_horizons}
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          末步 MAE：{formatMetric(metrics.last_horizon.masked_mae, 3)}
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          末步 RMSE：{formatMetric(metrics.last_horizon.masked_rmse, 3)}
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
          末步 R²：{formatMetric(metrics.last_horizon.r2, 4)}
        </span>
      </div>

      {metricsNote ? (
        <div className="mt-3 text-xs leading-6 text-slate-500">{metricsNote}</div>
      ) : null}
    </section>
  );
}

export default ModelMetricsPanel;
