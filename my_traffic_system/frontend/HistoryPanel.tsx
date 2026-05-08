import React from "react";

import type { DecisionHistoryItem, PredictionHistoryItem, ServiceLogItem, TrafficHistoryResponse } from "./types";

export interface HistoryPanelProps {
  history?: TrafficHistoryResponse | null;
  isLoading?: boolean;
  errorMessage?: string | null;
  onRefresh: () => void;
}

function formatDateTime(value: string): string {
  const date = new Date(value.replace(" ", "T"));
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function shortId(value: string): string {
  return value.length > 8 ? value.slice(0, 8) : value;
}

function formatNumber(value: number | undefined, digits = 1): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

function decisionSummary(item: DecisionHistoryItem): string {
  const structuredSummary = item.structured_strategy?.strategy_summary?.trim();
  if (structuredSummary) {
    return structuredSummary;
  }
  return item.strategy_text.split(/\r?\n/).find((line) => line.trim())?.trim() ?? "暂无策略摘要";
}

function PredictionRecord({ item }: { item: PredictionHistoryItem }): JSX.Element {
  return (
    <article className="rounded-2xl border border-slate-200 bg-slate-50 px-3 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <span>{formatDateTime(item.created_at)}</span>
        <span>#{shortId(item.record_id)}</span>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-2 text-sm text-slate-700">
        <span className="font-medium text-slate-900">{item.model_name}</span>
        <span>{item.dataset_name}</span>
        <span>样本偏移 {item.sample_offset}</span>
      </div>
      <div className="mt-2 flex flex-wrap gap-2 text-xs">
        <span className="rounded-full border border-slate-200 bg-white px-2 py-1 text-slate-600">
          {item.cache_hit ? "缓存命中" : "实时推理"}
        </span>
        <span className="rounded-full border border-slate-200 bg-white px-2 py-1 text-slate-600">
          流量 {formatNumber(item.kpi_snapshot?.veh_per_hour)} 辆/小时
        </span>
        <span className="rounded-full border border-slate-200 bg-white px-2 py-1 text-slate-600">
          压力 {formatNumber((item.kpi_snapshot?.pressure_score ?? 0) * 100, 0)}%
        </span>
      </div>
    </article>
  );
}

function DecisionRecord({ item }: { item: DecisionHistoryItem }): JSX.Element {
  return (
    <article className="rounded-2xl border border-slate-200 bg-slate-50 px-3 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <span>{formatDateTime(item.created_at)}</span>
        <span>#{shortId(item.record_id)}</span>
      </div>
      <div className="mt-2 line-clamp-3 text-sm leading-6 text-slate-700">{decisionSummary(item)}</div>
      <div className="mt-2 flex flex-wrap gap-2 text-xs">
        <span
          className={`rounded-full border px-2 py-1 ${
            item.is_fallback
              ? "border-amber-200 bg-amber-50 text-amber-700"
              : "border-emerald-200 bg-emerald-50 text-emerald-700"
          }`}
        >
          {item.is_fallback ? "AI 容灾" : "AI 在线"}
        </span>
        <span className="rounded-full border border-slate-200 bg-white px-2 py-1 text-slate-600">
          {item.llm_provider}
        </span>
      </div>
    </article>
  );
}

function ServiceLogRecord({ item }: { item: ServiceLogItem }): JSX.Element {
  return (
    <article className="rounded-2xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-medium text-slate-700">{item.event_type}</span>
        <span>{formatDateTime(item.created_at)}</span>
      </div>
      <div className="mt-1 line-clamp-2">{item.level}：{item.detail}</div>
    </article>
  );
}

export function HistoryPanel({
  history,
  isLoading = false,
  errorMessage = null,
  onRefresh,
}: HistoryPanelProps): JSX.Element {
  const predictionRecords = history?.prediction_records ?? [];
  const decisionRecords = history?.decision_records ?? [];
  const serviceLogs = history?.service_logs ?? [];

  return (
    <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-indigo-600">运行追踪</div>
          <h2 className="mt-1 text-lg font-semibold text-slate-900">历史记录追踪</h2>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={isLoading}
          className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-600 transition hover:border-slate-300 hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isLoading ? "刷新中" : "刷新"}
        </button>
      </div>

      {errorMessage ? (
        <div className="mb-3 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
          {errorMessage}
        </div>
      ) : null}

      <div className="grid gap-4 xl:grid-cols-2">
        <div>
          <div className="mb-2 text-sm font-medium text-slate-800">最近预测</div>
          <div className="space-y-2">
            {predictionRecords.length > 0 ? (
              predictionRecords.slice(0, 4).map((item) => <PredictionRecord key={item.record_id} item={item} />)
            ) : (
              <div className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-3 py-6 text-sm text-slate-500">
                暂无预测记录。
              </div>
            )}
          </div>
        </div>

        <div>
          <div className="mb-2 text-sm font-medium text-slate-800">最近决策</div>
          <div className="space-y-2">
            {decisionRecords.length > 0 ? (
              decisionRecords.slice(0, 4).map((item) => <DecisionRecord key={item.record_id} item={item} />)
            ) : (
              <div className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-3 py-6 text-sm text-slate-500">
                暂无 AI 决策记录。
              </div>
            )}
          </div>
        </div>
      </div>

      {serviceLogs.length > 0 ? (
        <div className="mt-4">
          <div className="mb-2 text-sm font-medium text-slate-800">服务日志</div>
          <div className="grid gap-2 lg:grid-cols-3">
            {serviceLogs.slice(0, 3).map((item) => (
              <ServiceLogRecord key={item.id} item={item} />
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}

export default HistoryPanel;
