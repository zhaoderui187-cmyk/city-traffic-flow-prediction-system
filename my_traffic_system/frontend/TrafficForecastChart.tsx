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

export interface TrafficForecastChartProps {
  data: TrafficChartPoint[];
  height?: number;
}

function formatTooltipValue(value: number | string): string {
  const numericValue = Number(value);
  if (!Number.isFinite(numericValue)) {
    return String(value);
  }
  return `${numericValue.toFixed(2)} Veh/h`;
}

export function TrafficForecastChart({
  data,
  height = 360,
}: TrafficForecastChartProps): JSX.Element {
  const hasActualTraffic = data.some((item) => item.actualTraffic !== undefined);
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
