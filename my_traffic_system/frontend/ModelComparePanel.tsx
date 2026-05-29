/**
 * @file 多模型预测对比面板组件
 *
 * 允许用户同时运行多个模型的预测，以折线图形式对比各模型的预测曲线，
 * 并展示各模型的关键指标差异。
 */

import React, { useCallback, useEffect, useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ResponsiveContainer,
} from "recharts";

import { requestPrediction, TrafficApiError } from "./trafficApi";
import type { TrafficModelName, TrafficPredictResponse } from "./types";

/** 模型配置：名称、权重路径、曲线颜色 */
interface ModelConfig {
  name: TrafficModelName;
  weightsPath: string;
  color: string;
  label: string;
}

/** 对比面板属性 */
export interface ModelComparePanelProps {
  /** 可用的模型配置列表 */
  models: ModelConfig[];
  /** 数据集名称 */
  datasetName: string;
  /** 场景参数（传递给预测请求） */
  scenarioParams?: Record<string, number>;
  /** 交通上下文 */
  trafficContext?: Record<string, number | string>;
}

/** 单个模型的对比结果 */
interface ModelCompareResult {
  name: TrafficModelName;
  label: string;
  color: string;
  mae?: number;
  rmse?: number;
  loading: boolean;
  error?: string;
  predictions?: number[];
}

/** 对比图表数据点 */
interface CompareChartPoint {
  index: number;
  timeLabel: string;
  actual?: number;
  [modelKey: string]: number | string | undefined;
}

const MODEL_COLORS: Record<string, string> = {
  AGCRN: "#3b82f6",
  DCRNN: "#f59e0b",
  STGCN: "#10b981",
  GWNet: "#8b5cf6",
};

const MODEL_LABELS: Record<string, string> = {
  AGCRN: "AGCRN",
  DCRNN: "DCRNN",
  STGCN: "STGCN",
  GWNet: "GWNet",
};

/**
 * 多模型对比面板组件
 */
export function ModelComparePanel({
  models,
  datasetName,
  scenarioParams,
  trafficContext,
}: ModelComparePanelProps): JSX.Element {
  const [results, setResults] = useState<ModelCompareResult[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [actualSeries, setActualSeries] = useState<number[] | null>(null);

  /** 运行所有模型的预测 */
  const runComparison = useCallback(async () => {
    setIsRunning(true);
    // 初始化结果
    const initResults: ModelCompareResult[] = models.map((m) => ({
      name: m.name,
      label: m.label,
      color: m.color,
      loading: true,
    }));
    setResults(initResults);

    // 并行请求所有模型
    const promises = models.map(async (m): Promise<ModelCompareResult> => {
      try {
        const response = await requestPrediction({
          model_name: m.name,
          weights_path: m.weightsPath,
          dataset_name: datasetName,
          sample_offset: 0,
          horizon_steps: 12,
          generator_params: scenarioParams ? {
            rainfall_mm: scenarioParams.rainfall_mm ?? 0,
            large_event_density: scenarioParams.large_event_density ?? 0,
          } : undefined,
          traffic_context: trafficContext as any,
        });

        // 提取第一个节点的预测序列
        const preds = response.predictions;
        let nodePreds: number[] = [];
        if (Array.isArray(preds) && preds.length > 0) {
          if (Array.isArray(preds[0])) {
            // (T, N, D) or (T, N)
            nodePreds = preds.map((step: any) => {
              if (Array.isArray(step[0])) return step[0][0];
              return step[0];
            });
          } else {
            nodePreds = preds as number[];
          }
        }

        // 提取评估指标
        const se = (response as any).scenario_evaluation;
        return {
          name: m.name,
          label: m.label,
          color: m.color,
          loading: false,
          mae: se?.global_mae,
          rmse: se?.global_rmse,
          predictions: nodePreds,
        };
      } catch (err) {
        return {
          name: m.name,
          label: m.label,
          color: m.color,
          loading: false,
          error: err instanceof TrafficApiError ? err.detail as string ?? err.message : String(err),
        };
      }
    });

    const settled = await Promise.all(promises);
    setResults(settled);

    // 提取实际观测序列（从第一个成功的响应中）
    try {
      const firstResponse = await requestPrediction({
        model_name: models[0].name,
        weights_path: models[0].weightsPath,
        dataset_name: datasetName,
        sample_offset: 0,
        horizon_steps: 12,
      });
      const actual = firstResponse.actual_series;
      if (Array.isArray(actual) && actual.length > 0) {
        if (Array.isArray(actual[0])) {
          setActualSeries((actual as number[][]).map((s) => s[0]));
        } else {
          setActualSeries(actual as number[]);
        }
      }
    } catch {
      // 忽略
    }

    setIsRunning(false);
  }, [models, datasetName, scenarioParams, trafficContext]);

  /** 构建图表数据 */
  const chartData: CompareChartPoint[] = React.useMemo(() => {
    const maxLen = Math.max(
      12,
      ...results.filter((r) => r.predictions).map((r) => r.predictions!.length),
    );
    const points: CompareChartPoint[] = [];
    for (let i = 0; i < maxLen; i++) {
      const point: CompareChartPoint = {
        index: i,
        timeLabel: `T+${i + 1}`,
      };
      if (actualSeries && i < actualSeries.length) {
        point.actual = actualSeries[i];
      }
      for (const r of results) {
        if (r.predictions && i < r.predictions.length) {
          point[r.name] = r.predictions[i];
        }
      }
      points.push(point);
    }
    return points;
  }, [results, actualSeries]);

  return (
    <section className="rounded-[24px] border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-xs uppercase tracking-[0.24em] text-indigo-600">模型对比</div>
          <h2 className="mt-1 text-lg font-semibold text-slate-900">多模型预测对比分析</h2>
        </div>
        <button
          type="button"
          onClick={() => void runComparison()}
          disabled={isRunning}
          className="rounded-full border border-indigo-200 bg-indigo-50 px-4 py-1.5 text-xs font-medium text-indigo-700 transition hover:bg-indigo-100 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isRunning ? "对比中..." : "运行对比"}
        </button>
      </div>

      {/* 指标对比表 */}
      {results.some((r) => !r.loading) && (
        <div className="mb-4 overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-left">
                <th className="pb-2 pr-4 font-medium text-slate-500">模型</th>
                <th className="pb-2 pr-4 font-medium text-slate-500">场景 MAE</th>
                <th className="pb-2 pr-4 font-medium text-slate-500">场景 RMSE</th>
                <th className="pb-2 font-medium text-slate-500">状态</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r) => (
                <tr key={r.name} className="border-b border-slate-100">
                  <td className="py-2 pr-4">
                    <span className="inline-flex items-center gap-2">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: r.color }} />
                      <span className="font-medium text-slate-800">{r.label}</span>
                    </span>
                  </td>
                  <td className="py-2 pr-4 font-mono text-slate-700">
                    {r.mae != null ? r.mae.toFixed(3) : "--"}
                  </td>
                  <td className="py-2 pr-4 font-mono text-slate-700">
                    {r.rmse != null ? r.rmse.toFixed(3) : "--"}
                  </td>
                  <td className="py-2">
                    {r.loading ? (
                      <span className="text-sky-600">加载中</span>
                    ) : r.error ? (
                      <span className="text-rose-600" title={r.error}>失败</span>
                    ) : (
                      <span className="text-emerald-600">完成</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* 对比折线图 */}
      {chartData.length > 0 && results.some((r) => r.predictions) ? (
        <ResponsiveContainer width="100%" height={280}>
          <LineChart data={chartData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="timeLabel" tick={{ fontSize: 11 }} />
            <YAxis tick={{ fontSize: 11 }} />
            <Tooltip
              contentStyle={{ borderRadius: 12, border: "1px solid #e2e8f0", fontSize: 12 }}
            />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {actualSeries && (
              <Line
                type="monotone"
                dataKey="actual"
                stroke="#94a3b8"
                strokeWidth={2}
                strokeDasharray="5 5"
                dot={false}
                name="实际观测"
              />
            )}
            {results
              .filter((r) => r.predictions)
              .map((r) => (
                <Line
                  key={r.name}
                  type="monotone"
                  dataKey={r.name}
                  stroke={r.color}
                  strokeWidth={2}
                  dot={false}
                  name={r.label}
                />
              ))}
          </LineChart>
        </ResponsiveContainer>
      ) : (
        <div className="flex h-[200px] items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500">
          点击"运行对比"按钮，同时运行多个模型并比较预测结果。
        </div>
      )}
    </section>
  );
}

export default ModelComparePanel;
