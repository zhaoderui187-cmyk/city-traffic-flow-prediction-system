/**
 * @file 交通预测 API 客户端
 *
 * 封装与后端交通流量预测服务的 HTTP 通信逻辑，提供以下能力：
 * - 发送交通流量预测请求（requestPrediction）
 * - 发送 LLM 大模型决策请求（requestLlmDecision）
 * - 统一的错误处理（TrafficApiError）
 * - 可配置的基础 URL、fetch 实现和请求中断信号
 */

import type {
  LLMDecisionRequest,
  LLMDecisionResponse,
  TrafficPredictRequest,
  TrafficPredictResponse,
} from "./types";

/**
 * 交通 API 自定义错误类
 *
 * 继承自 Error，在 HTTP 请求失败时抛出，携带 HTTP 状态码和后端返回的详细错误信息。
 */
export class TrafficApiError extends Error {
  /** HTTP 响应状态码 */
  status: number;
  /** 后端返回的错误详情（可能是字符串或结构化对象） */
  detail?: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = "TrafficApiError";
    this.status = status;
    this.detail = detail;
  }
}

/** API 客户端配置选项 */
export interface TrafficApiClientOptions {
  /** 后端服务的基础 URL（可选，默认为空即同源） */
  baseUrl?: string;
  /** 自定义的 fetch 实现（可选，默认使用全局 fetch） */
  fetchImpl?: typeof fetch;
  /** 请求中断信号（可选，用于取消正在进行的请求） */
  signal?: AbortSignal;
}

/**
 * 规范化基础 URL，移除末尾的斜杠
 * @param baseUrl - 原始基础 URL
 * @returns 移除末尾斜杠后的 URL
 */
function normalizeBaseUrl(baseUrl = ""): string {
  return baseUrl.replace(/\/+$/, "");
}

/**
 * 解析 HTTP 响应为 JSON 对象
 *
 * 若响应体为空则返回空对象，解析失败时将原始文本包装在 detail 字段中返回。
 * @param response - HTTP 响应对象
 * @returns 解析后的 JSON 数据
 */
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

/**
 * 通用 JSON POST 请求函数
 *
 * 向指定路径发送 JSON POST 请求，自动处理响应解析和错误抛出。
 * @typeParam TResponse - 期望的响应数据类型
 * @param path - API 路径（如 /api/predict）
 * @param payload - 请求体 JSON 数据
 * @param options - 客户端配置选项
 * @returns 解析后的响应数据
 * @throws {TrafficApiError} 当 HTTP 状态码非 2xx 时抛出
 */
async function postJson<TResponse>(
  path: string,
  payload: unknown,
  options: TrafficApiClientOptions = {},
): Promise<TResponse> {
  const fetchImpl = options.fetchImpl ?? fetch; // 使用自定义 fetch 或全局 fetch
  const url = `${normalizeBaseUrl(options.baseUrl)}${path}`; // 拼接完整请求 URL

  const response = await fetchImpl(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
    signal: options.signal, // 传递中断信号以支持请求取消
  });

  const data = await parseJsonResponse(response);
  if (!response.ok) {
    // 提取后端返回的 detail 字段作为错误详情
    const detail =
      typeof data === "object" && data !== null && "detail" in data
        ? (data as { detail?: unknown }).detail
        : data;
    throw new TrafficApiError(`接口请求失败：${path}`, response.status, detail);
  }

  return data as TResponse;
}

/**
 * 发送交通流量预测请求
 *
 * 向后端 /api/predict 接口发送预测请求，返回包含预测张量、KPI 和热力图的完整响应。
 * @param payload - 预测请求载荷
 * @param options - 客户端配置选项
 * @returns 预测响应数据
 */
export async function requestPrediction(
  payload: TrafficPredictRequest,
  options: TrafficApiClientOptions = {},
): Promise<TrafficPredictResponse> {
  return postJson<TrafficPredictResponse>("/api/predict", payload, options);
}

/**
 * 发送 LLM 大模型决策请求
 *
 * 向后端 /api/llm_decision 接口发送决策请求，获取 AI 生成的交通疏导策略。
 * @param payload - 决策请求载荷（包含拥堵指标和预测序列）
 * @param options - 客户端配置选项
 * @returns LLM 决策响应数据（包含策略文本和优化曲线）
 */
export async function requestLlmDecision(
  payload: LLMDecisionRequest,
  options: TrafficApiClientOptions = {},
): Promise<LLMDecisionResponse> {
  return postJson<LLMDecisionResponse>("/api/llm_decision", payload, options);
}
