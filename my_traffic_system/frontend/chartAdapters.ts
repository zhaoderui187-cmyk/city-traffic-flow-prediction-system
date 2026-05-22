/**
 * @file 图表数据适配器
 *
 * 负责将后端返回的原始预测张量转换为 Recharts 可直接渲染的
 * TrafficChartPoint[] 数据结构。核心功能包括：
 * - 从多维张量中提取指定节点的预测序列
 * - 将 AI 优化调整系数应用到基准预测曲线上
 * - 格式化时间戳为图表友好的标签
 * - 定义三条折线（观测值、基准预测、AI 优化）的样式配置
 */

import type {
  ChartBuildOptions,
  LLMDecisionResponse,
  NumericTensor,
  RechartsLineDefinition,
  TrafficChartPoint,
  TrafficPredictResponse,
} from "./types";

/**
 * 判断值是否为数组
 * @param value - 待检测的值
 * @returns 是否为数组
 */
function isArray(value: unknown): value is unknown[] {
  return Array.isArray(value);
}

/**
 * 将任意值安全转换为有限数值，非有限数时返回 0
 * @param value - 待转换的值
 * @returns 转换后的有限数值
 */
function toFiniteNumber(value: unknown): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

/**
 * 将优化调整系数逐元素乘到基准预测序列上
 *
 * 当 LLM 返回的 optimized_adjustments 存在但 optimized_curve 为空时，
 * 使用此函数将调整系数直接应用到基准预测值上，得到优化后的预测序列。
 * @param series - 基准预测值序列
 * @param adjustments - 各步长的调整系数（乘法因子）
 * @returns 调整后的预测序列
 */
export function applyAdjustmentsToSeries(series: number[], adjustments: number[]): number[] {
  return series.map((value, index) => {
    const factor = adjustments[index];
    if (!Number.isFinite(factor)) {
      return value;
    }
    return Number((value * factor).toFixed(6));
  });
}

/**
 * 从多维数值张量中提取指定节点的时间序列
 *
 * 支持 0-4 维张量的自动解析：
 * - 0 维（标量）：直接返回
 * - 1 维（向量）：当多节点时取指定节点，否则返回整个向量
 * - 2 维（矩阵）：每行取指定节点列的值
 * - 3 维（三维张量）：每步取指定节点和特征的值
 * - 4 维（四维张量）：每步取指定节点、特征的首元素
 *
 * @param tensor - 输入张量
 * @param options - 包含 nodeIndex、featureIndex、numNodes 的配置
 * @returns 提取后的一维数值序列
 */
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

/**
 * 从预测响应中提取指定节点的预测序列
 *
 * 自动处理单步预测和多步预测两种模式。单步预测且 output_dim > 1 时，
 * predictions 是 [num_nodes, output_dim] 的矩阵，需按节点索引取行。
 * @param response - 后端预测响应
 * @param options - 节点和特征索引配置
 * @returns 指定节点的预测值序列
 */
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

/**
 * 从预测响应中提取指定节点的实际观测序列
 * @param response - 后端预测响应（需包含 actual_series）
 * @param options - 节点和特征索引配置
 * @returns 实际观测值序列，无数据时返回空数组
 */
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

/**
 * 从 LLM 决策响应中提取优化后的预测曲线
 * @param response - LLM 决策响应（需包含 optimized_curve）
 * @param options - 节点和特征索引配置
 * @returns 优化后的预测值序列，无数据时返回空数组
 */
export function extractNodeOptimizedSeries(
  response: LLMDecisionResponse,
  options: ChartBuildOptions = {},
): number[] {
  if (response.optimized_curve == null) {
    return [];
  }
  return extractNodeSeriesFromTensor(response.optimized_curve, options);
}

/**
 * 将时间戳格式化为图表 X 轴标签
 *
 * 格式为 "MM-DD HH:mm"。若时间戳无效则返回 "T+N" 形式的回退标签。
 * @param timestamp - ISO 时间戳字符串
 * @param index - 数据点索引（用于生成回退标签）
 * @returns 格式化后的时间标签
 */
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

/**
 * 解析并补齐预测时间戳序列
 *
 * 优先使用响应中的 prediction_timestamps，其次使用 fallbackTimestamps。
 * 当时间戳数量与目标长度不匹配时进行截断或补齐（使用 "T+N" 格式）。
 * @param response - 预测响应
 * @param targetLength - 期望的时间戳数量（与预测步数一致）
 * @param fallbackTimestamps - 回退时间戳列表
 * @returns 长度为 targetLength 的时间戳数组
 */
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

/**
 * 构建图表渲染所需的完整数据点数组
 *
 * 这是图表适配器的核心函数，整合预测序列、实际观测序列和 AI 优化序列，
 * 生成 TrafficChartPoint[] 供 Recharts 折线图直接消费。
 *
 * 处理流程：
 * 1. 从预测响应中提取指定节点的基准预测序列
 * 2. 提取实际观测序列（如有）
 * 3. 提取或计算 AI 优化后的预测序列（优先用直接曲线，其次用调整系数）
 * 4. 解析时间戳并格式化为图表标签
 * 5. 组装为 TrafficChartPoint 数组
 *
 * @param predictResponse - 后端预测响应
 * @param llmDecisionResponse - LLM 决策响应（可选，无则不生成优化曲线）
 * @param options - 图表构建选项（节点索引、特征索引等）
 * @returns 图表数据点数组
 */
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

/**
 * Recharts 折线图的三条曲线定义
 *
 * 按顺序对应：历史观测流量（灰色）、模型基准预测（蓝色）、智能优化结果（绿色）。
 * TrafficForecastChart 组件根据数据中是否存在对应字段来决定是否渲染各条曲线。
 */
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
