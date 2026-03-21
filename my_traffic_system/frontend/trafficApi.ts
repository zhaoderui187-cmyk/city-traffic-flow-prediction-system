import {
  buildTrafficChartData,
  extractNodeOptimizedSeries,
  extractNodePredictionSeries,
} from "./chartAdapters";
import type {
  ChartBuildOptions,
  LLMDecisionRequest,
  LLMDecisionResponse,
  PredictionDecisionBundle,
  TrafficPredictRequest,
  TrafficPredictResponse,
} from "./types";

export class TrafficApiError extends Error {
  status: number;
  detail?: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = "TrafficApiError";
    this.status = status;
    this.detail = detail;
  }
}

export interface TrafficApiClientOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  signal?: AbortSignal;
}

function normalizeBaseUrl(baseUrl = ""): string {
  return baseUrl.replace(/\/+$/, "");
}

async function parseJsonResponse(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) {
    return {};
  }
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text };
  }
}

async function postJson<TResponse>(
  path: string,
  payload: unknown,
  options: TrafficApiClientOptions = {},
): Promise<TResponse> {
  const fetchImpl = options.fetchImpl ?? fetch;
  const url = `${normalizeBaseUrl(options.baseUrl)}${path}`;

  const response = await fetchImpl(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
    signal: options.signal,
  });

  const data = await parseJsonResponse(response);
  if (!response.ok) {
    const detail =
      typeof data === "object" && data !== null && "detail" in data
        ? (data as { detail?: unknown }).detail
        : data;
    throw new TrafficApiError(`Request failed for ${path}`, response.status, detail);
  }

  return data as TResponse;
}

export async function requestPrediction(
  payload: TrafficPredictRequest,
  options: TrafficApiClientOptions = {},
): Promise<TrafficPredictResponse> {
  return postJson<TrafficPredictResponse>("/api/predict", payload, options);
}

export async function requestLlmDecision(
  payload: LLMDecisionRequest,
  options: TrafficApiClientOptions = {},
): Promise<LLMDecisionResponse> {
  return postJson<LLMDecisionResponse>("/api/llm_decision", payload, options);
}

export async function requestPredictionAndDecision(
  predictPayload: TrafficPredictRequest,
  congestionMetrics: LLMDecisionRequest["congestion_metrics"],
  options: TrafficApiClientOptions & ChartBuildOptions = {},
): Promise<PredictionDecisionBundle> {
  const predictResponse = await requestPrediction(predictPayload, options);
  const nodeSeries = extractNodePredictionSeries(predictResponse, options);
  const enrichedCongestionMetrics: Record<string, import("./types").JsonValue> = {
    ...(congestionMetrics as Record<string, import("./types").JsonValue>),
    hotspots:
      predictResponse.hotspot_labels && predictResponse.hotspot_labels.length > 0
        ? predictResponse.hotspot_labels
        : ((congestionMetrics as Record<string, import("./types").JsonValue>)?.hotspots ?? []),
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

  const llmPayload: LLMDecisionRequest = {
    congestion_metrics: enrichedCongestionMetrics,
    predicted_series: nodeSeries,
    horizon_steps: nodeSeries.length,
  };
  const llmDecisionResponse = await requestLlmDecision(llmPayload, options);
  const optimizedSeries = extractNodeOptimizedSeries(llmDecisionResponse, options);
  const chartData = buildTrafficChartData(predictResponse, llmDecisionResponse, options);

  return {
    predictResponse,
    llmDecisionResponse,
    nodeSeries,
    optimizedSeries,
    chartData,
  };
}
