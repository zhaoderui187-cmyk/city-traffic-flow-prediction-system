/**
 * @file 路网热点热力图面板组件
 *
 * 以网格热力图形式展示路网各节点的交通热点状态，包括：
 * - 可交互的热力图网格（点击选择节点查看详情）
 * - 选中节点的预测/观测流量和差值信息
 * - Top 5 高风险节点排行列表
 *
 * 热力图颜色根据 hotspot_score 相对值映射：蓝色（低）-> 黄色 -> 橙色 -> 红色（高）
 */

import React from "react";

import type { SpatialHeatmapCell } from "./types";

/** 热力图面板组件的属性接口 */
export interface TrafficHeatmapPanelProps {
  /** 空间热力图单元格数据数组 */
  heatmap?: SpatialHeatmapCell[];
  /** 当前选中的节点索引 */
  selectedNodeIndex: number;
  /** 节点选中回调函数 */
  onNodeSelect: (nodeIndex: number) => void;
  /** 是否正在加载中 */
  isLoading?: boolean;
}

/**
 * 格式化数值为指定小数位的字符串
 *
 * 若数值不是有限数则返回 "--" 占位符。
 * @param value - 待格式化的数值
 * @param digits - 小数位数，默认 2
 * @returns 格式化后的字符串
 */
function formatNumber(value: number | undefined, digits = 2): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

/**
 * 格式化差值为带正负号的字符串
 * @param value - 差值数值
 * @returns 如 "+3.5" 或 "-2.1" 格式的字符串
 */
function formatDelta(value: number): string {
  const prefix = value >= 0 ? "+" : "";
  return `${prefix}${value.toFixed(1)}`;
}

/**
 * 根据热点分值和最大分值计算热力图单元格的背景颜色
 *
 * 颜色梯度：蓝色（<36%）-> 黄色（36%-56%）-> 橙色（56%-76%）-> 红色（>76%）
 * @param score - 当前单元格的热点分值
 * @param maxScore - 所有单元格中的最大分值
 * @returns CSS 颜色字符串
 */
function heatColor(score: number, maxScore: number): string {
  const ratio = maxScore > 0 ? Math.max(0, Math.min(score / maxScore, 1)) : 0; // 归一化到 [0, 1]
  if (ratio >= 0.76) {
    return "#ef4444"; // 红色 - 高风险
  }
  if (ratio >= 0.56) {
    return "#f97316"; // 橙色 - 中高风险
  }
  if (ratio >= 0.36) {
    return "#f59e0b"; // 黄色 - 中等风险
  }
  return "#38bdf8"; // 蓝色 - 低风险
}

/**
 * 路网热点热力图面板组件
 *
 * 渲染可交互的网格热力图和 Top 5 高风险节点列表。
 * 点击网格中的节点可切换图表中展示的预测曲线。
 */
export function TrafficHeatmapPanel({
  heatmap = [],
  selectedNodeIndex,
  onNodeSelect,
  isLoading = false,
}: TrafficHeatmapPanelProps): JSX.Element {
  /** 将热点数据按行列排序后用于网格渲染 */
  const cells = [...heatmap].sort((left, right) => left.row - right.row || left.col - right.col);
  /** 计算网格列数（取所有单元格中最大的 col + 1） */
  const colCount = Math.max(1, ...cells.map((cell) => cell.col + 1));
  /** 找出最大热点分值用于颜色归一化 */
  const maxScore = Math.max(0, ...cells.map((cell) => cell.hotspot_score));
  /** 取热点分值最高的前 5 个节点作为高风险列表 */
  const topCells = [...cells].sort((left, right) => right.hotspot_score - left.hotspot_score).slice(0, 5);
  /** 查找当前选中节点的详细数据 */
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
