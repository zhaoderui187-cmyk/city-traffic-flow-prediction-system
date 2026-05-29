/**
 * @file 交通流量预测仪表盘主组件
 *
 * 作为系统的核心业务组件，TrafficDashboard 负责：
 * - 管理所有业务状态（环境参数、交通上下文、预测结果、AI 决策等）
 * - 协调子组件间的数据流转
 * - 发起后端预测请求和 LLM 决策请求
 * - 格式化和展示 AI 决策结果
 *
 * 布局结构：
 * 左侧：ControlPanel（参数控制）+ DecisionPanel（AI 决策输出）
 * 右侧：KPIBoard（指标）+ RiskAlertPanel（风险预警）+ ModelMetricsPanel（模型评估）
 *       + TrafficForecastChart（预测曲线）+ TrafficHeatmapPanel（热力图）
 */

import React, { useEffect, useState } from "react";

import { buildTrafficChartData, extractNodePredictionSeries } from "./chartAdapters";
import { ControlPanel, updateHotspotsForPeak } from "./ControlPanel";
import { KPIBoard } from "./KPIBoard";
import { ModelMetricsPanel } from "./ModelMetricsPanel";
import { RiskAlertPanel } from "./RiskAlertPanel";
import { TrafficHeatmapPanel } from "./TrafficHeatmapPanel";
import { TrafficForecastChart } from "./TrafficForecastChart";
import { ModelComparePanel } from "./ModelComparePanel";
import {
  requestLlmDecision,
  requestPrediction,
  TrafficApiError,
  type TrafficApiClientOptions,
} from "./trafficApi";
import type {
  AIEngineStatus,
  EnvironmentParamsState,
  JsonValue,
  KpiSnapshot,
  LLMDecisionRequest,
  LLMDecisionResponse,
  ModelMetricsSummary,
  TrafficChartPoint,
  TrafficContextState,
  TrafficModelName,
  TrafficPredictRequest,
  TrafficPredictResponse,
} from "./types";

/** 交通仪表盘组件的属性接口 */
export interface TrafficDashboardProps {
  /** AGCRN 模型权重文件路径 */
  weightsPath: string;
  /** 模型名称，默认 "AGCRN" */
  modelName?: TrafficModelName;
  /** 数据集名称，默认 "PEMSD4" */
  datasetName?: string;
  /** 后端服务基础 URL，默认为空（同源） */
  baseUrl?: string;
  /** 预处理配置文件路径（可选） */
  configJsonPath?: string;
  /** 运行时数据集名称（可选） */
  runtimeDatasetName?: string;
  /** 默认展示的节点索引 */
  nodeIndex?: number;
  /** 预测步长，默认 12 */
  horizonSteps?: number;
  /** 样本偏移量，默认 0 */
  sampleOffset?: number;
  /** 外部传入的 CSS 类名 */
  className?: string;
  /** AI 引擎状态变更回调（向上冒泡到 App 组件） */
  onAIEngineStatusChange?: (status: AIEngineStatus) => void;
}

/** 响应等级的中文标签映射 */
const COMMAND_LEVEL_LABELS: Record<string, string> = {
  green: "绿色",
  yellow: "黄色",
  orange: "橙色",
  red: "红色",
};

/**
 * 防抖 Hook
 *
 * 对频繁变化的值进行防抖处理，在指定延迟后才更新为最新值。
 * 用于避免用户快速拖动滑块时频繁发起预测请求。
 * @typeParam T - 值的类型
 * @param value - 需要防抖的值
 * @param delay - 防抖延迟时间（毫秒）
 * @returns 防抖后的值
 */
function useDebounce<T>(value: T, delay: number): T {
  const [debouncedValue, setDebouncedValue] = useState(value);

  useEffect(() => {
    // 设置延迟定时器，延迟后更新防抖值
    const timer = globalThis.setTimeout(() => {
      setDebouncedValue(value);
    }, delay);

    // 清理函数：值或延迟变化时取消上一次定时器
    return () => {
      globalThis.clearTimeout(timer);
    };
  }, [delay, value]);

  return debouncedValue;
}

/**
 * 格式化错误信息为用户友好的提示文字
 *
 * 按错误类型优先级提取详细信息：
 * 1. AbortError（请求被取消）：返回空字符串，不显示错误
 * 2. TrafficApiError：提取 detail 字段
 * 3. 通用 Error：使用 message
 * 4. 其他类型：返回通用提示
 * @param error - 捕获的错误对象
 * @returns 格式化后的错误提示文字
 */
function formatErrorMessage(error: unknown): string {
  if (error instanceof DOMException && error.name === "AbortError") {
    return "";
  }

  if (error instanceof TrafficApiError) {
    if (typeof error.detail === "string" && error.detail.trim()) {
      return error.detail;
    }
    if (error.detail != null) {
      try {
        return JSON.stringify(error.detail);
      } catch {
        return error.message;
      }
    }
    return error.message;
  }

  if (error instanceof Error) {
    return error.message;
  }

  return "页面请求失败，请检查后端服务运行状态。";
}

/**
 * 构建 LLM 决策请求的载荷数据
 *
 * 整合预测响应中的指标数据和交通上下文，生成发送给大模型的决策请求体。
 * 包括：拥堵指标（含预测流量、实际流量、压力评分等）和指定节点的预测序列。
 * @param predictResponse - 后端预测响应
 * @param congestionMetrics - 交通上下文状态
 * @param nodeIndex - 当前选中的节点索引
 * @returns LLM 决策请求载荷
 */
function buildDecisionPayload(
  predictResponse: TrafficPredictResponse,
  congestionMetrics: TrafficContextState,
  nodeIndex: number,
): LLMDecisionRequest {
  const nodeSeries = extractNodePredictionSeries(predictResponse, { nodeIndex });
  const enrichedCongestionMetrics: Record<string, JsonValue> = {
    congestion_index: congestionMetrics.congestion_index,
    avg_speed_kmh: congestionMetrics.avg_speed_kmh,
    queue_length: congestionMetrics.queue_length,
    intersection_saturation: congestionMetrics.intersection_saturation,
    incident_count: congestionMetrics.incident_count,
    peak_period: congestionMetrics.peak_period,
    hotspots:
      predictResponse.hotspot_labels && predictResponse.hotspot_labels.length > 0
        ? predictResponse.hotspot_labels
        : congestionMetrics.hotspots,
    dataset_name: predictResponse.dataset_name,
    model_name: predictResponse.model_name,
  };

  if (predictResponse.kpi_snapshot?.veh_per_hour !== undefined) {
    enrichedCongestionMetrics.predicted_veh_per_hour = predictResponse.kpi_snapshot.veh_per_hour;
  }
  if (predictResponse.kpi_snapshot?.actual_veh_per_hour !== undefined) {
    enrichedCongestionMetrics.actual_veh_per_hour = predictResponse.kpi_snapshot.actual_veh_per_hour;
  }
  if (predictResponse.kpi_snapshot?.pressure_score !== undefined) {
    enrichedCongestionMetrics.pressure_score = predictResponse.kpi_snapshot.pressure_score;
  }

  return {
    congestion_metrics: enrichedCongestionMetrics,
    predicted_series: nodeSeries,
    horizon_steps: nodeSeries.length,
  };
}

/**
 * 将英文响应等级转换为中文标签
 * @param commandLevel - 英文等级标识（green/yellow/orange/red）
 * @returns 中文等级标签
 */
function formatCommandLevel(commandLevel: string): string {
  return COMMAND_LEVEL_LABELS[commandLevel.trim().toLowerCase()] ?? commandLevel;
}

/**
 * 格式化策略列表为带标签的中文文本
 *
 * 将字符串数组中的每项去除末尾标点后用分号连接。
 * @param label - 列表标签（如"行动方案"、"公众引导"）
 * @param items - 策略项字符串数组
 * @returns 格式化后的文本，空数组返回空字符串
 */
function formatStrategyList(label: string, items: string[]): string {
  const normalizedItems = items
    .map((item) => item.trim().replace(/[。；;]+$/g, ""))
    .filter(Boolean);
  if (normalizedItems.length === 0) {
    return "";
  }
  return `${label}：${normalizedItems.join("；")}。`;
}

/**
 * 将旧版英文策略文本本地化为中文
 *
 * 替换策略文本中的英文标签（如 [Response Level]、[Strategy] 等）为对应中文。
 * @param text - 原始英文策略文本
 * @returns 本地化后的中文策略文本
 */
function localizeLegacyStrategyText(text: string): string {
  return text
    .replace(/\[Response Level\]\s*(green|yellow|orange|red)/gi, (_, level: string) => {
      return `响应等级：${formatCommandLevel(level)}`;
    })
    .replace(/\[Strategy\]\s*/g, "策略摘要：")
    .replace(/\[Action Plan\]\s*/g, "行动方案：")
    .replace(/\[Public Guidance\]\s*/g, "公众引导：")
    .replace(/\[Risk Controls\]\s*/g, "风险控制：");
}

/**
 * 将 LLM 决策响应格式化为用于界面展示的文本
 *
 * 优先使用结构化策略（structured_strategy），依次拼接响应等级、
 * 策略摘要、行动方案、公众引导、风险控制等字段。
 * 若无结构化策略则回退到本地化的原始策略文本。
 * @param response - LLM 决策响应
 * @returns 格式化后的展示文本
 */
function formatDecisionForDisplay(response: LLMDecisionResponse): string {
  const strategy = response.structured_strategy;
  if (strategy) {
    const lines = [
      `响应等级：${formatCommandLevel(strategy.command_level)}`,
      strategy.strategy_summary.trim() ? `策略摘要：${strategy.strategy_summary.trim()}` : "",
      formatStrategyList("行动方案", strategy.action_plan),
      formatStrategyList("公众引导", strategy.public_guidance),
      formatStrategyList("风险控制", strategy.risk_controls),
    ].filter(Boolean);

    if (lines.length > 0) {
      return lines.join("\n");
    }
  }

  return localizeLegacyStrategyText(response.strategy_text ?? "");
}

/**
 * AI 引擎状态徽章组件
 *
 * 根据 AI 引擎状态显示不同颜色的圆角标签：
 * - 加载中：蓝色脉冲动画 + "AI 正在生成建议"
 * - 容灾模式：琥珀色 + "AI 容灾模式"
 * - 在线：绿色 + "AI 在线决策"
 */
function AIEngineBadge({
  status,
  isDecisionLoading,
}: {
  status: AIEngineStatus;
  isDecisionLoading: boolean;
}): JSX.Element {
  if (isDecisionLoading) {
    return (
      <div className="inline-flex items-center gap-2 rounded-full border border-sky-200 bg-sky-50 px-3 py-1 text-xs text-sky-700">
        <span className="h-2 w-2 animate-pulse rounded-full bg-sky-500" />
        <span>AI 正在生成建议</span>
      </div>
    );
  }

  if (status.isFallback === true) {
    return (
      <div className="inline-flex items-center gap-2 rounded-full border border-amber-200 bg-amber-50 px-3 py-1 text-xs text-amber-700">
        <span className="h-2 w-2 rounded-full bg-amber-500" />
        <span>AI 容灾模式</span>
      </div>
    );
  }

  return (
    <div className="inline-flex items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs text-emerald-700">
      <span className="h-2 w-2 rounded-full bg-emerald-500" />
      <span>AI 在线决策</span>
    </div>
  );
}

/**
 * AI 决策输出面板组件
 *
 * 展示 AI 生成的交通疏导建议，包括：
 * - "生成AI建议"按钮（预测完成后可用）
 * - AI 引擎状态徽章
 * - 错误提示（如有）
 * - 决策文本内容区域（可滚动）
 */
function DecisionPanel({
  status,
  strategyText,
  isDecisionLoading,
  canGenerate,
  onGenerate,
  decisionErrorMessage,
}: {
  status: AIEngineStatus;
  strategyText: string;
  isDecisionLoading: boolean;
  canGenerate: boolean;
  onGenerate: () => void;
  decisionErrorMessage: string | null;
}): JSX.Element {
  let displayText = "预测结果就绪后，点击“生成AI建议”即可获得交通疏导策略。";
  if (isDecisionLoading) {
    displayText = "正在基于最新预测结果生成交通疏导建议，请稍候。";
  } else if (strategyText.trim()) {
    displayText = strategyText;
  } else if (!canGenerate) {
    displayText = "请先等待模型完成本轮交通流量预测，再生成 AI 疏导建议。";
  }

  return (
    <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-emerald-600">决策输出</div>
          <h2 className="mt-1 text-lg font-semibold text-slate-900">交通疏导建议</h2>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onGenerate}
            disabled={!canGenerate || isDecisionLoading}
            className="rounded-full border border-sky-200 bg-sky-50 px-3 py-1 text-xs text-sky-700 transition hover:border-sky-300 hover:bg-sky-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isDecisionLoading ? "生成中..." : "生成AI建议"}
          </button>
          <AIEngineBadge status={status} isDecisionLoading={isDecisionLoading} />
        </div>
      </div>

      {decisionErrorMessage ? (
        <div className="mb-3 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
          {decisionErrorMessage}
        </div>
      ) : null}

      <div className="max-h-[300px] overflow-y-auto rounded-2xl border border-slate-200 bg-slate-50 px-4 py-4 text-sm leading-7 text-slate-700">
        {displayText}
      </div>
    </section>
  );
}

/**
 * 交通流量预测仪表盘主组件
 *
 * 整合所有子组件，管理业务状态的完整生命周期。
 * 当环境参数或交通上下文变化时（经防抖后），自动发起新的预测请求。
 * 用户可通过"生成AI建议"按钮触发 LLM 大模型决策。
 */
export function TrafficDashboard({
  weightsPath,
  modelName = "AGCRN",
  datasetName = "PEMSD4",
  baseUrl = "",
  configJsonPath,
  runtimeDatasetName,
  nodeIndex = 0,
  horizonSteps = 12,
  sampleOffset = 0,
  className = "",
  onAIEngineStatusChange,
}: TrafficDashboardProps): JSX.Element {
  // ---- 环境参数状态（初始值：中性，无场景扰动，展示纯模型预测） ----
  const [environmentParams, setEnvironmentParams] = useState<EnvironmentParamsState>({
    rainfall_mm: 0,
    large_event_density: 0,
  });
  // ---- 交通上下文状态（初始值：中性，所有归一化指标为 0，multiplier = 1.0） ----
  const [trafficContext, setTrafficContext] = useState<TrafficContextState>({
    congestion_index: 0,
    avg_speed_kmh: 102,
    queue_length: 0,
    intersection_saturation: 1.0,
    incident_count: 0,
    peak_period: "flat_period",
    hotspots: updateHotspotsForPeak("flat_period"),
  });
  /** 预测请求是否正在加载 */
  const [isLoading, setIsLoading] = useState(false);
  /** AI 决策请求是否正在加载 */
  const [isDecisionLoading, setIsDecisionLoading] = useState(false);
  /** 转换后的图表数据点数组 */
  const [chartData, setChartData] = useState<TrafficChartPoint[]>([]);
  /** KPI 指标快照 */
  const [kpiSnapshot, setKpiSnapshot] = useState<KpiSnapshot | null>(null);
  /** 模型评估指标 */
  const [modelMetrics, setModelMetrics] = useState<ModelMetricsSummary | null>(null);
  /** 预测请求的错误提示信息 */
  const [predictionErrorMessage, setPredictionErrorMessage] = useState<string | null>(null);
  /** AI 决策请求的错误提示信息 */
  const [decisionErrorMessage, setDecisionErrorMessage] = useState<string | null>(null);
  /** AI 生成的策略展示文本 */
  const [strategyText, setStrategyText] = useState("");
  /** 是否命中后端缓存 */
  const [cacheHit, setCacheHit] = useState(false);
  /** AI 引擎运行状态 */
  const [aiEngineStatus, setAiEngineStatus] = useState<AIEngineStatus>({});
  /** 最新一次预测响应的快照（用于构建决策请求和图表数据） */
  const [predictResponseSnapshot, setPredictResponseSnapshot] = useState<TrafficPredictResponse | null>(null);
  /** 最新一次 LLM 决策响应的快照 */
  const [llmDecisionSnapshot, setLlmDecisionSnapshot] = useState<LLMDecisionResponse | null>(null);
  /** 决策请求发送时的交通上下文快照 */
  const [decisionContextSnapshot, setDecisionContextSnapshot] = useState<TrafficContextState | null>(null);
  /** 当前选中的节点索引（可在热力图中切换） */
  const [selectedNodeIndex, setSelectedNodeIndex] = useState(nodeIndex);

  /** 对环境参数进行 300ms 防抖，避免快速调整时频繁请求 */
  const debouncedEnvironmentParams = useDebounce(environmentParams, 300);
  /** 对交通上下文进行 300ms 防抖 */
  const debouncedTrafficContext = useDebounce(trafficContext, 300);

  /** AI 引擎状态变更时向上冒泡通知 App 组件 */
  useEffect(() => {
    onAIEngineStatusChange?.(aiEngineStatus);
  }, [aiEngineStatus, onAIEngineStatusChange]);

  /** 外部 nodeIndex 属性变化时同步更新内部选中节点状态 */
  useEffect(() => {
    setSelectedNodeIndex(nodeIndex);
  }, [nodeIndex]);

  /** 预测响应或选中节点变化时，重新构建图表数据 */
  useEffect(() => {
    if (!predictResponseSnapshot) {
      setChartData([]);
      return;
    }

    setChartData(
      buildTrafficChartData(predictResponseSnapshot, llmDecisionSnapshot ?? undefined, {
        nodeIndex: selectedNodeIndex,
      }),
    );
  }, [llmDecisionSnapshot, predictResponseSnapshot, selectedNodeIndex]);

  /**
   * 核心副作用：发起交通流量预测请求
   *
   * 当防抖后的环境参数或交通上下文变化时触发。
   * 使用 AbortController 支持请求取消，避免组件卸载后的状态更新。
   * 请求完成后更新图表数据、KPI 快照和模型评估指标。
   */
  useEffect(() => {
    let cancelled = false; // 取消标志，防止组件卸载后更新状态
    const predictController = new AbortController(); // 请求中断控制器

    async function fetchPrediction(): Promise<void> {
      // 权重路径为空时显示提示信息
      if (!weightsPath.trim()) {
        setIsLoading(false);
        setChartData([]);
        setKpiSnapshot(null);
        setStrategyText("");
        setAiEngineStatus({});
        setPredictResponseSnapshot(null);
        setLlmDecisionSnapshot(null);
        setDecisionContextSnapshot(null);
        setPredictionErrorMessage("请先提供可用的 AGCRN 模型权重文件，再启动在线推理。");
        return;
      }

      const requestOptions: TrafficApiClientOptions = {
        baseUrl,
        signal: predictController.signal,
      };

      const predictPayload: TrafficPredictRequest = {
        model_name: modelName,
        weights_path: weightsPath,
        dataset_name: datasetName,
        config_json_path: configJsonPath,
        runtime_dataset_name: runtimeDatasetName,
        sample_offset: sampleOffset,
        horizon_steps: horizonSteps,
        generator_params: {
          rainfall_mm: debouncedEnvironmentParams.rainfall_mm,
          large_event_density: debouncedEnvironmentParams.large_event_density,
        },
        traffic_context: debouncedTrafficContext,
        runtime_overrides: {
          output_window: horizonSteps,
        },
      };

      setIsLoading(true); // 开始加载
      setPredictionErrorMessage(null); // 清除上次的错误信息
      setDecisionErrorMessage(null);
      setStrategyText(""); // 清除上次的策略文本
      setAiEngineStatus({}); // 重置 AI 引擎状态
      setLlmDecisionSnapshot(null); // 清除上次的决策快照

      try {
        const predictResponse = await requestPrediction(predictPayload, requestOptions);

        if (cancelled) {
          return;
        }

        setPredictResponseSnapshot(predictResponse);
        setDecisionContextSnapshot(debouncedTrafficContext);
        // 更新选中节点索引（确保不超过可用节点数）
        setSelectedNodeIndex((current) =>
          predictResponse.num_nodes > 0 && current >= predictResponse.num_nodes ? 0 : current,
        );
        setKpiSnapshot(predictResponse.kpi_snapshot ?? null);
        setModelMetrics(predictResponse.model_metrics ?? null);
        setCacheHit(predictResponse.cache_hit ?? false);
      } catch (error) {
        // 忽略取消的请求和 AbortError
        if (cancelled || (error instanceof DOMException && error.name === "AbortError")) {
          return;
        }

        const message = formatErrorMessage(error);
        if (message) {
          setPredictionErrorMessage(message);
        }
        setChartData([]);
        setKpiSnapshot(null);
        setModelMetrics(null);
        setCacheHit(false);
        setPredictResponseSnapshot(null);
        setLlmDecisionSnapshot(null);
        setDecisionContextSnapshot(null);
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    void fetchPrediction(); // 发起异步预测请求

    // 清理函数：组件卸载或依赖变化时取消请求
    return () => {
      cancelled = true;
      predictController.abort();
    };
  }, [
    baseUrl,
    configJsonPath,
    datasetName,
    debouncedEnvironmentParams,
    debouncedTrafficContext,
    horizonSteps,
    modelName,
    runtimeDatasetName,
    sampleOffset,
    weightsPath,
  ]);

  /**
   * 处理生成 AI 决策建议的点击事件
   *
   * 构建决策请求载荷，调用 LLM 大模型 API 获取交通疏导策略，
   * 然后格式化策略文本并更新 AI 引擎状态。
   */
  async function handleGenerateDecision(): Promise<void> {
    if (!predictResponseSnapshot || !decisionContextSnapshot || isDecisionLoading) {
      return;
    }

    setIsDecisionLoading(true);
    setDecisionErrorMessage(null);

    try {
      const llmPayload = buildDecisionPayload(predictResponseSnapshot, decisionContextSnapshot, selectedNodeIndex);
      const llmDecisionResponse = await requestLlmDecision(llmPayload, { baseUrl });
      const nextStrategyText = formatDecisionForDisplay(llmDecisionResponse);
      const nextAiStatus: AIEngineStatus = {
        isFallback: llmDecisionResponse.is_fallback,
        fallbackReason: llmDecisionResponse.fallback_reason,
      };

      setLlmDecisionSnapshot(llmDecisionResponse);
      setStrategyText(nextStrategyText);
      setAiEngineStatus(nextAiStatus);
    } catch (error) {
      const message = formatErrorMessage(error);
      if (message) {
        setDecisionErrorMessage(`AI 建议生成失败：${message}`);
      } else {
        setDecisionErrorMessage("AI 建议生成失败，请稍后重试。");
      }
    } finally {
      setIsDecisionLoading(false);
    }
  }

  return (
    <div className={className}>
      <div className="flex flex-col gap-4 xl:flex-row xl:items-start">
        <div className="space-y-4 xl:w-[320px] xl:flex-none">
          <ControlPanel
            environmentParams={environmentParams}
            trafficContext={trafficContext}
            onEnvironmentParamsChange={setEnvironmentParams}
            onTrafficContextChange={setTrafficContext}
          />

          <DecisionPanel
            status={aiEngineStatus}
            strategyText={strategyText}
            isDecisionLoading={isDecisionLoading}
            canGenerate={Boolean(predictResponseSnapshot) && !isLoading}
            onGenerate={() => {
              void handleGenerateDecision();
            }}
            decisionErrorMessage={decisionErrorMessage}
          />
        </div>

        <div className="min-w-0 flex-1 space-y-4">
          <KPIBoard
            kpiSnapshot={kpiSnapshot}
            latestPrediction={chartData[chartData.length - 1]?.prediction}
            latestActual={chartData[chartData.length - 1]?.actualTraffic}
            latestOptimized={chartData[chartData.length - 1]?.aiOptimizedPrediction}
            isLoading={isLoading}
            cacheHit={cacheHit}
          />

          <RiskAlertPanel
            kpiSnapshot={kpiSnapshot}
            heatmap={predictResponseSnapshot?.spatial_heatmap ?? []}
            trafficContext={trafficContext}
            isLoading={isLoading}
          />

          <ModelMetricsPanel metrics={modelMetrics} scenarioEvaluation={predictResponseSnapshot?.scenario_evaluation ?? null} />

          <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-xs uppercase tracking-[0.24em] text-sky-600">核心结果</div>
                <h2 className="mt-1 text-lg font-semibold text-slate-900">短时交通流量预测曲线</h2>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">{modelName}</span>
                <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">{datasetName}</span>
                <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1">
                  节点 #{selectedNodeIndex}
                </span>
              </div>
            </div>

            {predictionErrorMessage ? (
              <div className="mb-3 rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
                {predictionErrorMessage}
              </div>
            ) : null}

            {isLoading ? (
              <div className="flex h-[320px] items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500">
                正在执行在线推理，请稍候。
              </div>
            ) : chartData.length > 0 ? (
              <TrafficForecastChart data={chartData} height={320} />
            ) : (
              <div className="flex h-[320px] items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500">
                当前尚无可展示的预测结果。
              </div>
            )}
          </section>

          <TrafficHeatmapPanel
            heatmap={predictResponseSnapshot?.spatial_heatmap ?? []}
            networkEdges={predictResponseSnapshot?.network_edges}
            selectedNodeIndex={selectedNodeIndex}
            onNodeSelect={setSelectedNodeIndex}
            isLoading={isLoading}
          />

          {/* 多模型对比面板 */}
          <ModelComparePanel
            models={[
              { name: "AGCRN", weightsPath: "my_traffic_system/weights/agcrn_pemsd4_latest.m", color: "#3b82f6", label: "AGCRN（自适应图卷积循环）" },
              { name: "DCRNN", weightsPath: "my_traffic_system/weights/dcrnn_pemsd4_latest.m", color: "#f59e0b", label: "DCRNN（扩散卷积循环）" },
              { name: "STGCN", weightsPath: "my_traffic_system/weights/stgcn_pemsd4_latest.m", color: "#10b981", label: "STGCN（时空图卷积）" },
              { name: "GWNet", weightsPath: "my_traffic_system/weights/gwnet_pemsd4_latest.m", color: "#8b5cf6", label: "GWNet（Graph WaveNet）" },
            ]}
            datasetName={datasetName}
            scenarioParams={{
              rainfall_mm: environmentParams.rainfall_mm,
              large_event_density: environmentParams.large_event_density,
            }}
            trafficContext={trafficContext as unknown as Record<string, number | string>}
          />
        </div>
      </div>
    </div>
  );
}

export default TrafficDashboard;
