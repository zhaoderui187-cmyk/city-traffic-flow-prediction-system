/** @file 交通预测 API 客户端 — 封装与后端的 HTTP 通信 */

import type {
  LLMDecisionRequest,
  LLMDecisionResponse,
  TrafficPredictRequest,
  TrafficPredictResponse,
} from "./types";

/** 交通 API 错误类，携带 HTTP 状态码和后端详情 */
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

/** 数据集导入请求参数 */
export interface DatasetImportPayload {
  dataset_name: string;
  geo_file: File;
  rel_file: File;
  dyna_file: File;
}

/** 数据集导入响应 */
export interface DatasetImportResponse {
  success: boolean;
  dataset_name: string;
  dataset_dir: string;
  files: Record<string, string>;
  line_counts: Record<string, number>;
  data_col: string[];
}

/** API 客户端配置选项 */
export interface TrafficApiClientOptions {
  baseUrl?: string;        // 后端基础 URL，默认同源
  fetchImpl?: typeof fetch; // 自定义 fetch 实现
  signal?: AbortSignal;    // 请求中断信号
}

/** 移除末尾斜杠 */
function normalizeBaseUrl(baseUrl = ""): string {
  return baseUrl.replace(/\/+$/, "");
}

/** 解析响应为 JSON，空 body 返回 {} */
async function parseJsonResponse(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) return {};
  try { return JSON.parse(text); } catch { return { detail: text }; }
}

/** 通用 JSON POST 请求，非 2xx 时抛出 TrafficApiError */
async function postJson<TResponse>(
  path: string,
  payload: unknown,
  options: TrafficApiClientOptions = {},
): Promise<TResponse> {
  const fetchImpl = options.fetchImpl ?? fetch;
  const url = `${normalizeBaseUrl(options.baseUrl)}${path}`;

  const response = await fetchImpl(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: options.signal,
  });

  const data = await parseJsonResponse(response);
  if (!response.ok) {
    const detail =
      typeof data === "object" && data !== null && "detail" in data
        ? (data as { detail?: unknown }).detail
        : data;
    throw new TrafficApiError(`接口请求失败：${path}`, response.status, detail);
  }
  return data as TResponse;
}

/** 发送数据集导入请求（multipart/form-data） */
export async function importDataset(
  payload: DatasetImportPayload,
  options: TrafficApiClientOptions = {},
): Promise<DatasetImportResponse> {
  const fetchImpl = options.fetchImpl ?? fetch;
  const url = `${normalizeBaseUrl(options.baseUrl)}/api/datasets/import`;

  const formData = new FormData();
  formData.append("dataset_name", payload.dataset_name);
  formData.append("geo_file", payload.geo_file);
  formData.append("rel_file", payload.rel_file);
  formData.append("dyna_file", payload.dyna_file);

  const response = await fetchImpl(url, { method: "POST", body: formData, signal: options.signal });
  const data = await parseJsonResponse(response);
  if (!response.ok) {
    const detail =
      typeof data === "object" && data !== null && "detail" in data
        ? (data as { detail?: unknown }).detail
        : data;
    throw new TrafficApiError("数据集导入失败", response.status, detail);
  }
  return data as DatasetImportResponse;
}

/** 发送交通流量预测请求 */
export async function requestPrediction(
  payload: TrafficPredictRequest,
  options: TrafficApiClientOptions = {},
): Promise<TrafficPredictResponse> {
  return postJson<TrafficPredictResponse>("/api/predict", payload, options);
}

/** 发送 LLM 大模型决策请求 */
export async function requestLlmDecision(
  payload: LLMDecisionRequest,
  options: TrafficApiClientOptions = {},
): Promise<LLMDecisionResponse> {
  return postJson<LLMDecisionResponse>("/api/llm_decision", payload, options);
}
