import React, { useEffect, useState } from "react";

import { buildTrafficChartData, extractNodePredictionSeries } from "./chartAdapters";
import { ControlPanel, updateHotspotsForPeak } from "./ControlPanel";
import { KPIBoard } from "./KPIBoard";
import { ModelMetricsPanel } from "./ModelMetricsPanel";
import { TrafficForecastChart } from "./TrafficForecastChart";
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
  ModelMetricsSummary,
  TrafficChartPoint,
  TrafficContextState,
  TrafficModelName,
  TrafficPredictRequest,
  TrafficPredictResponse,
} from "./types";

export interface TrafficDashboardProps {
  weightsPath: string;
  modelName?: TrafficModelName;
  datasetName?: string;
  baseUrl?: string;
  configJsonPath?: string;
  runtimeDatasetName?: string;
  nodeIndex?: number;
  horizonSteps?: number;
  sampleOffset?: number;
  className?: string;
  onAIEngineStatusChange?: (status: AIEngineStatus) => void;
}

interface StrategyHistoryItem {
  id: string;
  createdAt: string;
  text: string;
  isFallback: boolean;
}

function useDebounce<T>(value: T, delay: number): T {
  const [debouncedValue, setDebouncedValue] = useState(value);

  useEffect(() => {
    const timer = globalThis.setTimeout(() => {
      setDebouncedValue(value);
    }, delay);

    return () => {
      globalThis.clearTimeout(timer);
    };
  }, [delay, value]);

  return debouncedValue;
}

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

function AIEngineBadge({
  status,
  isDecisionLoading,
}: {
  status: AIEngineStatus;
  isDecisionLoading: boolean;
}): JSX.Element {
  if (isDecisionLoading) {
    return (
      <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1 text-xs text-cyan-300">
        <span className="h-2 w-2 animate-pulse rounded-full bg-cyan-400" />
        <span>AI 正在生成建议</span>
      </div>
    );
  }

  if (status.isFallback === true) {
    return (
      <div className="inline-flex items-center gap-2 rounded-full border border-yellow-400/20 bg-yellow-400/10 px-3 py-1 text-xs text-yellow-300">
        <span className="h-2 w-2 rounded-full bg-yellow-400" />
        <span>AI 容灾模式</span>
      </div>
    );
  }

  return (
    <div className="inline-flex items-center gap-2 rounded-full border border-green-400/20 bg-green-400/10 px-3 py-1 text-xs text-green-300">
      <span className="h-2 w-2 rounded-full bg-green-400" />
      <span>AI 在线决策</span>
    </div>
  );
}

function DecisionPanel({
  status,
  strategyText,
  history,
  isDecisionLoading,
  canGenerate,
  onGenerate,
  decisionErrorMessage,
}: {
  status: AIEngineStatus;
  strategyText: string;
  history: StrategyHistoryItem[];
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
    <section className="flex flex-col rounded-[24px] border border-slate-800 bg-slate-900/95 p-4 xl:h-[620px]">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-emerald-300">决策输出</div>
          <h2 className="mt-1 text-lg font-semibold text-white">交通疏导建议</h2>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onGenerate}
            disabled={!canGenerate || isDecisionLoading}
            className="rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1 text-xs text-cyan-300 transition hover:border-cyan-300/40 hover:bg-cyan-400/15 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isDecisionLoading ? "生成中..." : "生成AI建议"}
          </button>
          <AIEngineBadge status={status} isDecisionLoading={isDecisionLoading} />
        </div>
      </div>

      {decisionErrorMessage ? (
        <div className="mb-3 rounded-2xl border border-yellow-400/20 bg-yellow-400/10 px-4 py-3 text-sm text-yellow-100">
          {decisionErrorMessage}
        </div>
      ) : null}

      <div className="mb-3 max-h-[220px] overflow-y-auto rounded-2xl border border-slate-800 bg-slate-950 px-4 py-4 text-sm leading-7 text-slate-200">
        {displayText}
      </div>

      <div className="flex min-h-0 flex-1 flex-col">
        <div className="mb-2 text-sm font-medium text-slate-200">历史决策记录</div>
        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-1">
          {history.length > 0 ? (
            history.map((item, index) => (
              <article
                key={item.id}
                className="rounded-2xl border border-slate-800 bg-slate-950/90 px-3 py-3 text-sm text-slate-200"
              >
                <div className="mb-2 flex items-center justify-between gap-2 text-xs text-slate-500">
                  <span>{index === 0 ? "最新结果" : `历史记录 ${index}`}</span>
                  <span>{item.createdAt}</span>
                </div>
                <div className="line-clamp-6 whitespace-pre-line leading-6">{item.text}</div>
                <div className="mt-2 flex flex-wrap gap-2">
                  <span
                    className={`rounded-full border px-2 py-1 text-[11px] ${
                      item.isFallback
                        ? "border-yellow-400/20 bg-yellow-400/10 text-yellow-300"
                        : "border-green-400/20 bg-green-400/10 text-green-300"
                    }`}
                  >
                    {index === 0
                      ? item.isFallback
                        ? "最近一次容灾结果"
                        : "最近一次在线结果"
                      : "历史记录"}
                  </span>
                </div>
              </article>
            ))
          ) : (
            <div className="rounded-2xl border border-dashed border-slate-700 bg-slate-950/80 px-3 py-6 text-sm text-slate-400">
              当前尚无历史决策记录。
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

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
  const [environmentParams, setEnvironmentParams] = useState<EnvironmentParamsState>({
    rainfall_mm: 18,
    large_event_density: 0.35,
  });
  const [trafficContext, setTrafficContext] = useState<TrafficContextState>({
    congestion_index: 6.8,
    avg_speed_kmh: 24,
    queue_length: 168,
    intersection_saturation: 1.08,
    incident_count: 1,
    peak_period: "evening_peak",
    hotspots: updateHotspotsForPeak("evening_peak"),
  });
  const [isLoading, setIsLoading] = useState(false);
  const [isDecisionLoading, setIsDecisionLoading] = useState(false);
  const [chartData, setChartData] = useState<TrafficChartPoint[]>([]);
  const [kpiSnapshot, setKpiSnapshot] = useState<KpiSnapshot | null>(null);
  const [modelMetrics, setModelMetrics] = useState<ModelMetricsSummary | null>(null);
  const [predictionErrorMessage, setPredictionErrorMessage] = useState<string | null>(null);
  const [decisionErrorMessage, setDecisionErrorMessage] = useState<string | null>(null);
  const [strategyText, setStrategyText] = useState("");
  const [cacheHit, setCacheHit] = useState(false);
  const [aiEngineStatus, setAiEngineStatus] = useState<AIEngineStatus>({});
  const [strategyHistory, setStrategyHistory] = useState<StrategyHistoryItem[]>([]);
  const [predictResponseSnapshot, setPredictResponseSnapshot] = useState<TrafficPredictResponse | null>(null);
  const [decisionContextSnapshot, setDecisionContextSnapshot] = useState<TrafficContextState | null>(null);

  const debouncedEnvironmentParams = useDebounce(environmentParams, 300);
  const debouncedTrafficContext = useDebounce(trafficContext, 300);

  useEffect(() => {
    onAIEngineStatusChange?.(aiEngineStatus);
  }, [aiEngineStatus, onAIEngineStatusChange]);

  useEffect(() => {
    let cancelled = false;
    const predictController = new AbortController();

    async function fetchPrediction(): Promise<void> {
      if (!weightsPath.trim()) {
        setIsLoading(false);
        setChartData([]);
        setKpiSnapshot(null);
        setStrategyText("");
        setAiEngineStatus({});
        setPredictResponseSnapshot(null);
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
        libcity_overrides: {
          output_window: horizonSteps,
        },
      };

      setIsLoading(true);
      setPredictionErrorMessage(null);
      setDecisionErrorMessage(null);
      setStrategyText("");
      setAiEngineStatus({});

      try {
        const predictResponse = await requestPrediction(predictPayload, requestOptions);

        if (cancelled) {
          return;
        }

        setPredictResponseSnapshot(predictResponse);
        setDecisionContextSnapshot(debouncedTrafficContext);
        setChartData(buildTrafficChartData(predictResponse, undefined, { nodeIndex }));
        setKpiSnapshot(predictResponse.kpi_snapshot ?? null);
        setModelMetrics(predictResponse.model_metrics ?? null);
        setCacheHit(predictResponse.cache_hit ?? false);
      } catch (error) {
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
        setDecisionContextSnapshot(null);
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    void fetchPrediction();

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
    nodeIndex,
    runtimeDatasetName,
    sampleOffset,
    weightsPath,
  ]);

  async function handleGenerateDecision(): Promise<void> {
    if (!predictResponseSnapshot || !decisionContextSnapshot || isDecisionLoading) {
      return;
    }

    setIsDecisionLoading(true);
    setDecisionErrorMessage(null);

    try {
      const llmPayload = buildDecisionPayload(predictResponseSnapshot, decisionContextSnapshot, nodeIndex);
      const llmDecisionResponse = await requestLlmDecision(llmPayload, { baseUrl });
      const nextStrategyText = llmDecisionResponse.strategy_text ?? "";
      const nextAiStatus: AIEngineStatus = {
        isFallback: llmDecisionResponse.is_fallback,
        fallbackReason: llmDecisionResponse.fallback_reason,
      };

      setChartData(buildTrafficChartData(predictResponseSnapshot, llmDecisionResponse, { nodeIndex }));
      setStrategyText(nextStrategyText);
      setAiEngineStatus(nextAiStatus);

      if (nextStrategyText.trim()) {
        setStrategyHistory((previous) => {
          const historyItem: StrategyHistoryItem = {
            id: `${Date.now()}-${previous.length}`,
            createdAt: new Date().toLocaleTimeString("zh-CN", { hour12: false }),
            text: nextStrategyText,
            isFallback: nextAiStatus.isFallback === true,
          };

          if (
            previous[0] &&
            previous[0].text === historyItem.text &&
            previous[0].isFallback === historyItem.isFallback
          ) {
            return previous;
          }

          return [historyItem, ...previous].slice(0, 12);
        });
      }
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
            history={strategyHistory}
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

          <ModelMetricsPanel metrics={modelMetrics} />

          <section className="rounded-[24px] border border-slate-800 bg-slate-900/95 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-xs uppercase tracking-[0.24em] text-cyan-300">核心结果</div>
                <h2 className="mt-1 text-lg font-semibold text-white">短时交通流量预测曲线</h2>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">{modelName}</span>
                <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">{datasetName}</span>
                <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1">节点 #{nodeIndex}</span>
              </div>
            </div>

            {predictionErrorMessage ? (
              <div className="mb-3 rounded-2xl border border-rose-500/20 bg-rose-500/10 px-4 py-3 text-sm text-rose-100">
                {predictionErrorMessage}
              </div>
            ) : null}

            {isLoading ? (
              <div className="flex h-[320px] items-center justify-center rounded-2xl border border-dashed border-slate-700 bg-slate-950 text-sm text-slate-400">
                正在执行在线推理，请稍候。
              </div>
            ) : chartData.length > 0 ? (
              <TrafficForecastChart data={chartData} height={320} />
            ) : (
              <div className="flex h-[320px] items-center justify-center rounded-2xl border border-dashed border-slate-700 bg-slate-950 text-sm text-slate-400">
                当前尚无可展示的预测结果。
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}

export default TrafficDashboard;
