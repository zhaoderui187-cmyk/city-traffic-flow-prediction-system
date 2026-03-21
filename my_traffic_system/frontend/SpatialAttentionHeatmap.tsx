import React, { useState } from "react";
import * as d3 from "d3";

import type { SpatialHeatmapCell } from "./types";

export interface SpatialAttentionHeatmapProps {
  cells: SpatialHeatmapCell[];
  width?: number;
  height?: number;
}

function formatNumber(value: number | undefined, digits = 2): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

export function SpatialAttentionHeatmap({
  cells,
  width = 760,
  height = 380,
}: SpatialAttentionHeatmapProps): JSX.Element {
  const [activeCell, setActiveCell] = useState<SpatialHeatmapCell | null>(null);

  if (!cells.length) {
    return (
      <div className="flex h-[380px] items-center justify-center rounded-[28px] border border-dashed border-slate-700 bg-slate-950/60 text-sm text-slate-400">
        首次推理成功后，这里会显示空间注意力热力图。
      </div>
    );
  }

  const rows = Array.from(new Set(cells.map((cell) => cell.row))).sort((a, b) => a - b);
  const cols = Array.from(new Set(cells.map((cell) => cell.col))).sort((a, b) => a - b);
  const padding = { top: 24, right: 24, bottom: 24, left: 24 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;

  const xScale = d3
    .scaleBand<number>()
    .domain(cols)
    .range([padding.left, padding.left + plotWidth])
    .paddingInner(0.08)
    .paddingOuter(0.04);

  const yScale = d3
    .scaleBand<number>()
    .domain(rows)
    .range([padding.top, padding.top + plotHeight])
    .paddingInner(0.08)
    .paddingOuter(0.04);

  const maxHotspot = d3.max(cells, (cell) => cell.hotspot_score) ?? 1;
  const colorScale = d3.scaleSequential(d3.interpolateTurbo).domain([0, maxHotspot]);
  const pulseScale = d3.scaleLinear().domain([0, 1]).range([2, 12]).clamp(true);

  const topCells = [...cells]
    .sort((left, right) => right.hotspot_score - left.hotspot_score)
    .slice(0, 5);

  return (
    <section className="space-y-4 rounded-[28px] border border-cyan-500/20 bg-slate-900/80 p-5 shadow-[0_0_50px_rgba(8,145,178,0.08)]">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="text-[11px] uppercase tracking-[0.28em] text-cyan-200/80">空间视图</div>
          <h2 className="mt-2 text-xl font-semibold text-white">D3 空间注意力热力图</h2>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-300">
            该网格用于模拟卷积式空间编码器在当前拥堵压力下的激活状态，颜色越亮表示预测热点强度越高。
          </p>
        </div>
        <div className="rounded-2xl border border-slate-700 bg-slate-950/60 px-4 py-3 text-xs text-slate-300">
          {activeCell ? (
            <div className="space-y-1">
              <div className="font-medium text-white">节点 {activeCell.node_id}</div>
              <div>预测流量 {formatNumber(activeCell.predicted_flow, 2)}</div>
              <div>注意力 {formatNumber(activeCell.attention_score, 2)}</div>
              <div>压力值 {formatNumber(activeCell.pressure, 2)}</div>
            </div>
          ) : (
            <div>悬停任意网格，可查看该区域的空间压力详情。</div>
          )}
        </div>
      </div>

      <div className="overflow-x-auto rounded-[24px] border border-slate-800 bg-slate-950/70 p-4">
        <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full min-w-[680px]">
          <defs>
            <linearGradient id="attention-legend" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor={colorScale(0)} />
              <stop offset="50%" stopColor={colorScale(maxHotspot * 0.5)} />
              <stop offset="100%" stopColor={colorScale(maxHotspot)} />
            </linearGradient>
          </defs>

          {cells.map((cell) => {
            const x = xScale(cell.col) ?? padding.left;
            const y = yScale(cell.row) ?? padding.top;
            const widthValue = xScale.bandwidth();
            const heightValue = yScale.bandwidth();
            const cx = x + widthValue / 2;
            const cy = y + heightValue / 2;
            const fill = colorScale(cell.hotspot_score);

            return (
              <g
                key={`${cell.row}-${cell.col}-${cell.node_index}`}
                onMouseEnter={() => setActiveCell(cell)}
                onFocus={() => setActiveCell(cell)}
              >
                <rect
                  x={x}
                  y={y}
                  width={widthValue}
                  height={heightValue}
                  rx={8}
                  fill={fill}
                  opacity={0.82}
                  stroke="rgba(15,23,42,0.75)"
                  strokeWidth={1}
                />
                <circle
                  cx={cx}
                  cy={cy}
                  r={pulseScale(cell.attention_score)}
                  fill="rgba(255,255,255,0.18)"
                  stroke="rgba(255,255,255,0.65)"
                  strokeWidth={1}
                />
              </g>
            );
          })}

          <rect x={padding.left} y={height - 18} width={220} height={8} rx={999} fill="url(#attention-legend)" />
          <text x={padding.left} y={height - 24} fill="#94a3b8" fontSize="11">
            低压力
          </text>
          <text x={padding.left + 190} y={height - 24} fill="#94a3b8" fontSize="11">
            高压力
          </text>
        </svg>
      </div>

      <div className="grid gap-3 md:grid-cols-5">
        {topCells.map((cell) => (
          <div
            key={`rank-${cell.node_index}`}
            className="rounded-2xl border border-slate-800 bg-slate-950/60 px-4 py-3 text-sm text-slate-300"
          >
            <div className="text-xs uppercase tracking-[0.22em] text-slate-500">热点节点</div>
            <div className="mt-2 font-semibold text-white">#{cell.node_id}</div>
            <div className="mt-2">预测 {formatNumber(cell.predicted_flow, 1)}</div>
            <div>注意力 {formatNumber(cell.attention_score, 2)}</div>
          </div>
        ))}
      </div>
    </section>
  );
}

export default SpatialAttentionHeatmap;
