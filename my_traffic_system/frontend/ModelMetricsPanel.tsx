/**
 * @file 模型评估指标面板组件
 *
 * 展示当前部署模型在测试集上的真实评估结果，包括：
 * - 五项核心指标卡片：平均 MAE、RMSE、MAPE、R²、EVAR
 * - 末步指标标签（最后一个预测步长的 MAE、RMSE、R²）
 * - 评估步长信息和说明文字
 *
 * 默认采用掩码指标（masked_*）避免零值附近 MAPE 波动的影响。
 * 当无指标数据时组件返回 null 不渲染。
 */

import React from "react";

import type { ModelMetricsSummary, ScenarioAwareMetrics } from "./types";

/** 模型评估指标面板组件的属性接口 */
export interface ModelMetricsPanelProps {
  /** 模型评估指标汇总数据（可选，为空时不渲染） */
  metrics?: ModelMetricsSummary | null;
  /** 场景感知评估指标（可选） */
  scenarioEvaluation?: ScenarioAwareMetrics | null;
}

/** 评估指标说明文字 */
const METRICS_NOTE = "说明：结果按测试集聚合，已降低零值附近 MAPE 波动的影响。";

/**
 * 格式化评估指标数值
 * @param value - 指标数值
 * @param digits - 小数位数，默认 3
 * @returns 格式化后的字符串，非有限数返回 "--"
 */
function formatMetric(value: number | null | undefined, digits = 3): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

/**
 * 格式化百分比指标（如 MAPE，值为小数需乘以 100）
 * @param value - 小数形式的百分比值
 * @returns 格式化后的百分比字符串，非有限数返回 "--"
 */
function formatPercent(value: number | null | undefined): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return `${(Number(value) * 100).toFixed(2)}%`;
}

/**
 * 单个指标展示芯片组件
 *
 * 以卡片形式展示一项评估指标的标签和数值。
 * @param label - 指标名称
 * @param value - 格式化后的指标值
 */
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

/** 压力等级的中文标签和颜色映射 */
const PRESSURE_BAND_CONFIG: Record<string, { label: string; color: string; bg: string; border: string }> = {
  low: { label: "低压力", color: "text-emerald-700", bg: "bg-emerald-50", border: "border-emerald-200" },
  medium: { label: "中等压力", color: "text-amber-700", bg: "bg-amber-50", border: "border-amber-200" },
  high: { label: "高压力", color: "text-rose-700", bg: "bg-rose-50", border: "border-rose-200" },
};

/**
 * 模型评估指标面板组件
 *
 * 渲染模型在测试集上的五项核心评估指标卡片和末步指标标签，
 * 以及场景感知评估指标（如有）。
 * 当 metrics 为 null 或 undefined 时返回 null 不渲染任何内容。
 */
export function ModelMetricsPanel({
  metrics,
  scenarioEvaluation,
}: ModelMetricsPanelProps): JSX.Element | null {
  /** 无数据时不渲染 */
  if (!metrics) {
    return null;
  }

  /** 若后端返回了 note 字段则显示说明文字 */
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

      {/* 场景感知评估区域 */}
      {scenarioEvaluation ? (() => {
        const band = PRESSURE_BAND_CONFIG[scenarioEvaluation.pressure_band] ?? PRESSURE_BAND_CONFIG.low;
        const snap = scenarioEvaluation.scenario_params_snapshot;
        return (
          <div className="mt-4 rounded-2xl border border-slate-200 bg-slate-50 p-4">
            <div className="mb-2 flex items-center gap-2">
              <span className="text-xs uppercase tracking-[0.24em] text-slate-500">场景影响分析</span>
              <span className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${band.border} ${band.bg} ${band.color}`}>
                {band.label}
              </span>
            </div>
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="text-center">
                <div className="text-[11px] text-slate-500">压力评分</div>
                <div className="mt-1 text-base font-semibold text-slate-800">{formatMetric(scenarioEvaluation.pressure_score, 4)}</div>
              </div>
              <div className="text-center">
                <div className="text-[11px] text-slate-500">场景 MAE</div>
                <div className="mt-1 text-base font-semibold text-slate-800">{formatMetric(scenarioEvaluation.global_mae, 3)}</div>
              </div>
              <div className="text-center">
                <div className="text-[11px] text-slate-500">场景 RMSE</div>
                <div className="mt-1 text-base font-semibold text-slate-800">{formatMetric(scenarioEvaluation.global_rmse, 3)}</div>
              </div>
            </div>
            <div className="mt-2 flex flex-wrap gap-2 text-xs text-slate-500">
              {snap.rainfall_mm !== undefined && <span>降雨 {Number(snap.rainfall_mm).toFixed(0)}mm</span>}
              {snap.congestion_index !== undefined && <span>拥堵 {Number(snap.congestion_index).toFixed(1)}</span>}
              {snap.avg_speed_kmh !== undefined && <span>车速 {Number(snap.avg_speed_kmh).toFixed(0)}km/h</span>}
              {snap.queue_length !== undefined && <span>排队 {Number(snap.queue_length).toFixed(0)}</span>}
              {snap.incident_count !== undefined && <span>事故 {Number(snap.incident_count).toFixed(0)}</span>}
              <span className="text-slate-400">|</span>
              <span>高风险节点 {scenarioEvaluation.node_count_affected}</span>
            </div>
          </div>
        );
      })() : null}
    </section>
  );
}

export default ModelMetricsPanel;
