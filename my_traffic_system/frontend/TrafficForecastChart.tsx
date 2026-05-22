/**
 * @file 交通流量预测折线图组件
 *
 * 基于 Recharts 库渲染短时交通流量预测的折线图，展示三条曲线：
 * 1. 历史观测流量（灰色）- 仅当数据中包含实际观测值时显示
 * 2. 模型基准预测（蓝色）- 始终显示
 * 3. 智能优化结果（绿色）- 仅当 AI 决策返回优化曲线时显示
 *
 * 支持自定义图表高度，Tooltip 格式化显示"辆/小时"单位。
 */

import React from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { TRAFFIC_RECHARTS_LINES } from "./chartAdapters";
import type { TrafficChartPoint } from "./types";

/** 折线图组件的属性接口 */
export interface TrafficForecastChartProps {
  /** 图表数据点数组 */
  data: TrafficChartPoint[];
  /** 图表高度（像素），默认 360 */
  height?: number;
}

/**
 * 格式化 Tooltip 中显示的数值
 *
 * 将数值保留两位小数并添加"辆/小时"单位后缀。
 * @param value - 原始数值或字符串
 * @returns 格式化后的带单位字符串
 */
function formatTooltipValue(value: number | string): string {
  const numericValue = Number(value);
  if (!Number.isFinite(numericValue)) {
    return String(value);
  }
  return `${numericValue.toFixed(2)} 辆/小时`;
}

/**
 * 交通流量预测折线图组件
 *
 * 根据传入的数据点数组渲染 Recharts 折线图。
 * 自动检测数据中是否包含实际观测值和 AI 优化值，
 * 按需渲染对应曲线，避免绘制空数据线。
 */
export function TrafficForecastChart({
  data,
  height = 360,
}: TrafficForecastChartProps): JSX.Element {
  /** 检测数据中是否存在实际观测流量字段 */
  const hasActualTraffic = data.some((item) => item.actualTraffic !== undefined);
  /** 检测数据中是否存在 AI 优化预测字段 */
  const hasAiOptimized = data.some((item) => item.aiOptimizedPrediction !== undefined);

  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 16, right: 24, left: 8, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.22)" />
        <XAxis dataKey="timeLabel" tick={{ fill: "#475569", fontSize: 12 }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fill: "#475569", fontSize: 12 }} axisLine={false} tickLine={false} />
        <Tooltip
          contentStyle={{
            backgroundColor: "#ffffff",
            border: "1px solid rgba(148,163,184,0.28)",
            borderRadius: 16,
            color: "#0f172a",
            boxShadow: "0 12px 30px rgba(15,23,42,0.08)",
          }}
          formatter={(value) => formatTooltipValue(value as number)}
        />
        <Legend wrapperStyle={{ color: "#334155", fontSize: "12px" }} />

        {hasActualTraffic && (
          <Line
            type="monotone"
            dataKey={TRAFFIC_RECHARTS_LINES[0].dataKey}
            name={TRAFFIC_RECHARTS_LINES[0].name}
            stroke={TRAFFIC_RECHARTS_LINES[0].stroke}
            strokeWidth={TRAFFIC_RECHARTS_LINES[0].strokeWidth}
            dot={TRAFFIC_RECHARTS_LINES[0].dot}
            isAnimationActive={false}
          />
        )}

        <Line
          type="monotone"
          dataKey={TRAFFIC_RECHARTS_LINES[1].dataKey}
          name={TRAFFIC_RECHARTS_LINES[1].name}
          stroke={TRAFFIC_RECHARTS_LINES[1].stroke}
          strokeWidth={TRAFFIC_RECHARTS_LINES[1].strokeWidth}
          dot={TRAFFIC_RECHARTS_LINES[1].dot}
          isAnimationActive={false}
        />

        {hasAiOptimized && (
          <Line
            type="monotone"
            dataKey={TRAFFIC_RECHARTS_LINES[2].dataKey}
            name={TRAFFIC_RECHARTS_LINES[2].name}
            stroke={TRAFFIC_RECHARTS_LINES[2].stroke}
            strokeWidth={TRAFFIC_RECHARTS_LINES[2].strokeWidth}
            dot={TRAFFIC_RECHARTS_LINES[2].dot}
            isAnimationActive={false}
          />
        )}
      </LineChart>
    </ResponsiveContainer>
  );
}

export default TrafficForecastChart;
