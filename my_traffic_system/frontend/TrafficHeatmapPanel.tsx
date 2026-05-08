import React from "react";

import type { SpatialHeatmapCell } from "./types";

export interface TrafficHeatmapPanelProps {
  heatmap?: SpatialHeatmapCell[];
  selectedNodeIndex: number;
  onNodeSelect: (nodeIndex: number) => void;
  isLoading?: boolean;
}

function formatNumber(value: number | undefined, digits = 2): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

function formatDelta(value: number): string {
  const prefix = value >= 0 ? "+" : "";
  return `${prefix}${value.toFixed(1)}`;
}

function heatColor(score: number, maxScore: number): string {
  const ratio = maxScore > 0 ? Math.max(0, Math.min(score / maxScore, 1)) : 0;
  if (ratio >= 0.76) {
    return "#ef4444";
  }
  if (ratio >= 0.56) {
    return "#f97316";
  }
  if (ratio >= 0.36) {
    return "#f59e0b";
  }
  return "#38bdf8";
}

export function TrafficHeatmapPanel({
  heatmap = [],
  selectedNodeIndex,
  onNodeSelect,
  isLoading = false,
}: TrafficHeatmapPanelProps): JSX.Element {
  const cells = [...heatmap].sort((left, right) => left.row - right.row || left.col - right.col);
  const colCount = Math.max(1, ...cells.map((cell) => cell.col + 1));
  const maxScore = Math.max(0, ...cells.map((cell) => cell.hotspot_score));
  const topCells = [...cells].sort((left, right) => right.hotspot_score - left.hotspot_score).slice(0, 5);
  const selectedCell = cells.find((cell) => cell.node_index === selectedNodeIndex);

  return (
    <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-rose-600">空间热点</div>
          <h2 className="mt-1 text-lg font-semibold text-slate-900">路网热点热力图</h2>
        </div>
        <div className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-500">
          当前节点 #{selectedNodeIndex}
        </div>
      </div>

      {isLoading ? (
        <div className="flex h-[220px] items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500">
          正在刷新路网热点。
        </div>
      ) : cells.length === 0 ? (
        <div className="flex h-[220px] items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500">
          当前预测结果没有返回热点网格。
        </div>
      ) : (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_260px]">
          <div>
            <div
              className="grid gap-1 rounded-2xl border border-slate-200 bg-slate-50 p-3"
              style={{ gridTemplateColumns: `repeat(${colCount}, minmax(28px, 1fr))` }}
            >
              {cells.map((cell) => {
                const isSelected = cell.node_index === selectedNodeIndex;
                const backgroundColor = heatColor(cell.hotspot_score, maxScore);
                return (
                  <button
                    key={cell.node_index}
                    type="button"
                    title={`节点 ${cell.node_id}，热点分 ${formatNumber(cell.hotspot_score, 2)}，差值 ${formatDelta(
                      cell.delta_flow,
                    )}`}
                    onClick={() => onNodeSelect(cell.node_index)}
                    className={`aspect-square min-h-8 rounded-lg border text-[10px] font-semibold text-white transition ${
                      isSelected
                        ? "border-slate-900 ring-2 ring-slate-900 ring-offset-2"
                        : "border-white/60 hover:scale-[1.04]"
                    }`}
                    style={{ backgroundColor }}
                  >
                    {cell.node_index}
                  </button>
                );
              })}
            </div>

            {selectedCell ? (
              <div className="mt-3 flex flex-wrap gap-2 text-xs text-slate-600">
                <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
                  预测 {formatNumber(selectedCell.predicted_flow, 1)} 辆/小时
                </span>
                <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
                  观测 {formatNumber(selectedCell.actual_flow, 1)} 辆/小时
                </span>
                <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
                  差值 {formatDelta(selectedCell.delta_flow)} 辆/小时
                </span>
              </div>
            ) : null}
          </div>

          <div className="space-y-2">
            <div className="text-sm font-medium text-slate-800">Top 高风险节点</div>
            {topCells.map((cell, index) => (
              <button
                key={cell.node_index}
                type="button"
                onClick={() => onNodeSelect(cell.node_index)}
                className={`w-full rounded-2xl border px-3 py-2 text-left transition ${
                  cell.node_index === selectedNodeIndex
                    ? "border-sky-300 bg-sky-50"
                    : "border-slate-200 bg-slate-50 hover:border-slate-300"
                }`}
              >
                <div className="flex items-center justify-between gap-3 text-sm">
                  <span className="font-medium text-slate-800">
                    #{index + 1} 节点 {cell.node_id}
                  </span>
                  <span className="font-mono text-rose-600">{formatNumber(cell.hotspot_score, 2)}</span>
                </div>
                <div className="mt-1 text-xs text-slate-500">
                  压力 {formatNumber(cell.pressure, 2)} / 关注 {formatNumber(cell.attention_score, 2)}
                </div>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

export default TrafficHeatmapPanel;
