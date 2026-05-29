/**
 * @file 路网热点热力图面板组件
 *
 * 支持两种渲染模式：
 * 1. Leaflet 地图模式：当节点有地理坐标时，在 OpenStreetMap 上以
 *    CircleMarker 展示传感器节点，颜色映射热点评分
 * 2. CSS 网格回退模式：当无地理坐标时，使用原有网格热力图
 *
 * 两种模式都保留 Top 5 高风险节点列表和选中节点详情展示。
 */

import React, { useMemo } from "react";
import { MapContainer, TileLayer, CircleMarker, Popup, Polyline, useMap } from "react-leaflet";
import type { LatLngExpression } from "leaflet";

import type { SpatialHeatmapCell } from "./types";

/** 热力图面板组件的属性接口 */
export interface TrafficHeatmapPanelProps {
  /** 空间热力图单元格数据数组 */
  heatmap?: SpatialHeatmapCell[];
  /** 路网边列表 [origin_index, dest_index][] */
  networkEdges?: number[][];
  /** 当前选中的节点索引 */
  selectedNodeIndex: number;
  /** 节点选中回调函数 */
  onNodeSelect: (nodeIndex: number) => void;
  /** 是否正在加载中 */
  isLoading?: boolean;
}

/**
 * 格式化数值为指定小数位的字符串
 */
function formatNumber(value: number | undefined, digits = 2): string {
  if (!Number.isFinite(value)) {
    return "--";
  }
  return Number(value).toFixed(digits);
}

/**
 * 格式化差值为带正负号的字符串
 */
function formatDelta(value: number): string {
  const prefix = value >= 0 ? "+" : "";
  return `${prefix}${value.toFixed(1)}`;
}

/**
 * 根据热点分值和最大分值计算颜色
 *
 * 颜色梯度：蓝色（<36%）-> 黄色（36%-56%）-> 橙色（56%-76%）-> 红色（>76%）
 */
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

/** 地图自动飞行到选中节点的辅助组件 */
function FlyToSelected({ lat, lon }: { lat: number; lon: number }): JSX.Element | null {
  const map = useMap();
  React.useEffect(() => {
    map.flyTo([lat, lon], Math.max(map.getZoom(), 12), { duration: 0.6 });
  }, [lat, lon, map]);
  return null;
}

/**
 * Leaflet 地图模式的热力图组件
 */
function LeafletHeatmap({
  cells,
  maxScore,
  selectedNodeIndex,
  onNodeSelect,
  edges,
}: {
  cells: SpatialHeatmapCell[];
  maxScore: number;
  selectedNodeIndex: number;
  onNodeSelect: (idx: number) => void;
  edges?: number[][];
}): JSX.Element {
  // 计算地图中心点
  const center: LatLngExpression = useMemo(() => {
    const validCells = cells.filter((c) => c.lat != null && c.lon != null);
    if (validCells.length === 0) return [37.55, -122.15];
    const avgLat = validCells.reduce((sum, c) => sum + (c.lat ?? 0), 0) / validCells.length;
    const avgLon = validCells.reduce((sum, c) => sum + (c.lon ?? 0), 0) / validCells.length;
    return [avgLat, avgLon];
  }, [cells]);

  const selectedCell = cells.find((c) => c.node_index === selectedNodeIndex);
  const hasSelectedCoords = selectedCell?.lat != null && selectedCell?.lon != null;

  return (
    <MapContainer
      center={center}
      zoom={10}
      className="h-[360px] w-full rounded-2xl"
      style={{ background: "#e2e8f0" }}
    >
      <TileLayer
        attribution='&copy; <a href="https://carto.com/">CARTO</a> &copy; <a href="https://www.openstreetmap.org/copyright">OSM</a>'
        url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
      />
      {hasSelectedCoords && <FlyToSelected lat={selectedCell!.lat!} lon={selectedCell!.lon!} />}
      {/* 路网连接线（真实道路风格） */}
      {edges?.map((edge, idx) => {
        const from = cells.find((c) => c.node_index === edge[0]);
        const to = cells.find((c) => c.node_index === edge[1]);
        if (!from?.lat || !from?.lon || !to?.lat || !to?.lon) return null;
        const avgFlow = (from.predicted_flow + to.predicted_flow) / 2;
        const avgScore = (from.hotspot_score + to.hotspot_score) / 2;
        const color = heatColor(avgScore, maxScore);
        const weight = Math.max(3, Math.min(8, avgFlow / 30));
        return (
          <Polyline
            key={`edge-${idx}`}
            positions={[[from.lat, from.lon], [to.lat, to.lon]]}
            pathOptions={{
              color,
              weight,
              opacity: 0.8,
              lineCap: "round",
              lineJoin: "round",
            }}
          />
        );
      })}
      {/* 传感器节点 */}
      {cells.map((cell) => {
        if (cell.lat == null || cell.lon == null) return null;
        const isSelected = cell.node_index === selectedNodeIndex;
        const color = heatColor(cell.hotspot_score, maxScore);
        const radius = isSelected ? 10 : Math.max(4, Math.min(12, (cell.hotspot_score / (maxScore || 1)) * 12));
        return (
          <CircleMarker
            key={cell.node_index}
            center={[cell.lat, cell.lon]}
            radius={radius}
            pathOptions={{
              fillColor: color,
              fillOpacity: isSelected ? 0.9 : 0.7,
              color: isSelected ? "#0f172a" : "#ffffff",
              weight: isSelected ? 3 : 1,
            }}
            eventHandlers={{
              click: () => onNodeSelect(cell.node_index),
            }}
          >
            <Popup>
              <div className="text-xs">
                <div className="font-semibold">节点 {cell.node_id}</div>
                <div>热点分：{formatNumber(cell.hotspot_score, 2)}</div>
                <div>预测：{formatNumber(cell.predicted_flow, 1)} 辆/h</div>
                <div>差值：{formatDelta(cell.delta_flow)} 辆/h</div>
                <div>压力：{formatNumber(cell.pressure, 2)}</div>
              </div>
            </Popup>
          </CircleMarker>
        );
      })}
    </MapContainer>
  );
}

/**
 * CSS 网格回退模式的热力图组件
 */
function GridHeatmap({
  cells,
  colCount,
  maxScore,
  selectedNodeIndex,
  onNodeSelect,
}: {
  cells: SpatialHeatmapCell[];
  colCount: number;
  maxScore: number;
  selectedNodeIndex: number;
  onNodeSelect: (idx: number) => void;
}): JSX.Element {
  return (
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
            title={`节点 ${cell.node_id}，热点分 ${formatNumber(cell.hotspot_score, 2)}，差值 ${formatDelta(cell.delta_flow)}`}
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
  );
}

/**
 * 路网热点热力图面板组件
 *
 * 自动检测是否有地理坐标，选择 Leaflet 地图或 CSS 网格模式渲染。
 */
export function TrafficHeatmapPanel({
  heatmap = [],
  networkEdges,
  selectedNodeIndex,
  onNodeSelect,
  isLoading = false,
}: TrafficHeatmapPanelProps): JSX.Element {
  const cells = useMemo(
    () => [...heatmap].sort((a, b) => a.row - b.row || a.col - b.col),
    [heatmap],
  );
  const colCount = Math.max(1, ...cells.map((c) => c.col + 1));
  const maxScore = Math.max(0, ...cells.map((c) => c.hotspot_score));
  const topCells = useMemo(
    () => [...cells].sort((a, b) => b.hotspot_score - a.hotspot_score).slice(0, 5),
    [cells],
  );
  const selectedCell = cells.find((c) => c.node_index === selectedNodeIndex);

  /** 判断是否有地理坐标 */
  const hasGeoCoordinates = cells.some((c) => c.lat != null && c.lon != null && c.lat !== 0 && c.lon !== 0);

  return (
    <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-rose-600">空间热点</div>
          <h2 className="mt-1 text-lg font-semibold text-slate-900">
            {hasGeoCoordinates ? "路网交通热力图" : "路网热点热力图"}
          </h2>
          {hasGeoCoordinates && (
            <div className="mt-1 flex items-center gap-3 text-[10px] text-slate-400">
              <span className="inline-flex items-center gap-1"><span className="inline-block h-2 w-5 rounded-full bg-[#38bdf8]" />畅通</span>
              <span className="inline-flex items-center gap-1"><span className="inline-block h-2 w-5 rounded-full bg-[#f59e0b]" />缓行</span>
              <span className="inline-flex items-center gap-1"><span className="inline-block h-2 w-5 rounded-full bg-[#f97316]" />拥堵</span>
              <span className="inline-flex items-center gap-1"><span className="inline-block h-2 w-5 rounded-full bg-[#ef4444]" />严重拥堵</span>
              <span className="ml-2">| 线宽 = 流量大小</span>
            </div>
          )}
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
            {/* 热力图渲染：Leaflet 地图 或 CSS 网格 */}
            {hasGeoCoordinates ? (
              <LeafletHeatmap
                cells={cells}
                maxScore={maxScore}
                selectedNodeIndex={selectedNodeIndex}
                onNodeSelect={onNodeSelect}
                edges={networkEdges}
              />
            ) : (
              <GridHeatmap
                cells={cells}
                colCount={colCount}
                maxScore={maxScore}
                selectedNodeIndex={selectedNodeIndex}
                onNodeSelect={onNodeSelect}
              />
            )}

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
