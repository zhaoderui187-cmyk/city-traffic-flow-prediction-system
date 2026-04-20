import type {
  ChartBuildOptions,
  LLMDecisionResponse,
  NumericTensor,
  RechartsLineDefinition,
  TrafficChartPoint,
  TrafficPredictResponse,
} from "./types";

function isArray(value: unknown): value is unknown[] {
  return Array.isArray(value);
}

function toFiniteNumber(value: unknown): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

export function applyAdjustmentsToSeries(series: number[], adjustments: number[]): number[] {
  return series.map((value, index) => {
    const factor = adjustments[index];
    if (!Number.isFinite(factor)) {
      return value;
    }
    return Number((value * factor).toFixed(6));
  });
}

export function extractNodeSeriesFromTensor(
  tensor: NumericTensor,
  options: ChartBuildOptions & { numNodes?: number } = {},
): number[] {
  const { nodeIndex = 0, featureIndex = 0, numNodes = 1 } = options;

  if (typeof tensor === "number") {
    return [tensor];
  }

  if (!isArray(tensor) || tensor.length === 0) {
    return [];
  }

  const level1 = tensor[0];
  if (typeof level1 === "number") {
    const vector = tensor as number[];
    if (numNodes > 1) {
      return [toFiniteNumber(vector[nodeIndex] ?? vector[0] ?? 0)];
    }
    return vector.map(toFiniteNumber);
  }

  if (!isArray(level1) || level1.length === 0) {
    return [];
  }

  const level2 = level1[0];
  if (typeof level2 === "number") {
    const matrix = tensor as number[][];
    return matrix.map((step) => toFiniteNumber(step[nodeIndex] ?? step[0] ?? 0));
  }

  if (!isArray(level2) || level2.length === 0) {
    return [];
  }

  const level3 = level2[0];
  if (typeof level3 === "number") {
    const tensor3 = tensor as number[][][];
    return tensor3.map((step) => {
      const nodeSlice = step[nodeIndex] ?? step[0] ?? [];
      return toFiniteNumber(nodeSlice[featureIndex] ?? nodeSlice[0] ?? 0);
    });
  }

  const tensor4 = tensor as number[][][][];
  return tensor4.map((step) => {
    const nodeSlice = step[nodeIndex] ?? step[0] ?? [];
    const featureSlice = nodeSlice[featureIndex] ?? nodeSlice[0] ?? [];
    if (isArray(featureSlice)) {
      return toFiniteNumber(featureSlice[0] ?? 0);
    }
    return toFiniteNumber(featureSlice);
  });
}

export function extractNodePredictionSeries(
  response: TrafficPredictResponse,
  options: ChartBuildOptions = {},
): number[] {
  const { nodeIndex = 0, featureIndex = 0 } = options;

  if (
    response.single_step &&
    response.output_dim > 1 &&
    isArray(response.predictions) &&
    response.predictions.length > 0 &&
    isArray(response.predictions[0])
  ) {
    const matrix = response.predictions as number[][];
    const nodeSlice = matrix[nodeIndex] ?? matrix[0] ?? [];
    return [toFiniteNumber(nodeSlice[featureIndex] ?? nodeSlice[0] ?? 0)];
  }

  return extractNodeSeriesFromTensor(response.predictions, {
    ...options,
    numNodes: response.num_nodes,
  });
}

export function extractNodeActualSeries(
  response: TrafficPredictResponse,
  options: ChartBuildOptions = {},
): number[] {
  if (response.actual_series == null) {
    return [];
  }
  return extractNodeSeriesFromTensor(response.actual_series, {
    ...options,
    numNodes: response.num_nodes,
  });
}

export function extractNodeOptimizedSeries(
  response: LLMDecisionResponse,
  options: ChartBuildOptions = {},
): number[] {
  if (response.optimized_curve == null) {
    return [];
  }
  return extractNodeSeriesFromTensor(response.optimized_curve, options);
}

export function formatChartLabel(timestamp: string, index: number): string {
  if (!timestamp) {
    return `T+${index + 1}`;
  }

  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) {
    return timestamp;
  }

  const month = `${date.getMonth() + 1}`.padStart(2, "0");
  const day = `${date.getDate()}`.padStart(2, "0");
  const hour = `${date.getHours()}`.padStart(2, "0");
  const minute = `${date.getMinutes()}`.padStart(2, "0");
  return `${month}-${day} ${hour}:${minute}`;
}

export function resolvePredictionTimestamps(
  response: TrafficPredictResponse,
  targetLength: number,
  fallbackTimestamps: string[] = [],
): string[] {
  const source = response.prediction_timestamps?.length
    ? response.prediction_timestamps
    : fallbackTimestamps;

  if (!source.length) {
    return Array.from({ length: targetLength }, (_, index) => `T+${index + 1}`);
  }

  if (source.length === targetLength) {
    return source;
  }

  if (source.length > targetLength) {
    return source.slice(0, targetLength);
  }

  const padded = source.slice();
  for (let index = source.length; index < targetLength; index += 1) {
    padded.push(`T+${index + 1}`);
  }
  return padded;
}

export function buildTrafficChartData(
  predictResponse: TrafficPredictResponse,
  llmDecisionResponse?: LLMDecisionResponse,
  options: ChartBuildOptions = {},
): TrafficChartPoint[] {
  const nodeSeries = extractNodePredictionSeries(predictResponse, options);
  const actualSeries = options.actualSeries?.length
    ? options.actualSeries
    : extractNodeActualSeries(predictResponse, options);
  const directOptimizedSeries = llmDecisionResponse
    ? extractNodeOptimizedSeries(llmDecisionResponse, options)
    : [];
  const adjustments = llmDecisionResponse?.optimized_adjustments ?? [];
  const hasOptimization = directOptimizedSeries.length > 0 || adjustments.length > 0;
  const optimizedSeries = !hasOptimization
    ? []
    : directOptimizedSeries.length
      ? directOptimizedSeries
      : applyAdjustmentsToSeries(nodeSeries, adjustments);
  const targetLength = nodeSeries.length;
  const timestamps = resolvePredictionTimestamps(
    predictResponse,
    targetLength,
    options.fallbackTimestamps ?? [],
  );

  return nodeSeries.map((prediction, index) => {
    const optimized = optimizedSeries[index];
    return {
      index,
      timestamp: timestamps[index] ?? `T+${index + 1}`,
      timeLabel: formatChartLabel(timestamps[index] ?? "", index),
      actualTraffic: actualSeries[index],
      prediction,
      originalPrediction: prediction,
      aiOptimizedPrediction: optimized,
      aiOptimized: optimized,
      adjustment: adjustments[index],
    };
  });
}

export const TRAFFIC_RECHARTS_LINES: RechartsLineDefinition[] = [
  {
    dataKey: "actualTraffic",
    name: "历史观测流量",
    stroke: "#64748b",
    strokeWidth: 2,
    dot: false,
  },
  {
    dataKey: "prediction",
    name: "模型基准预测",
    stroke: "#2563eb",
    strokeWidth: 3,
    dot: false,
  },
  {
    dataKey: "aiOptimizedPrediction",
    name: "智能优化结果",
    stroke: "#16a34a",
    strokeWidth: 3,
    dot: false,
  },
];
