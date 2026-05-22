/**
 * @file 应用根组件
 *
 * 作为整个交通流量预测与决策推演系统的顶层组件，负责：
 * - 渲染页面头部（系统标题、描述、标签徽章、核心参数卡片）
 * - 管理 AI 引擎状态（在线 / 容灾回退）
 * - 挂载 TrafficDashboard 主仪表盘组件
 */

import React, { useState } from "react";

import { TrafficDashboard } from "./TrafficDashboard";
import type { AIEngineStatus } from "./types";

/** 默认的 AGCRN 模型权重文件路径 */
const DEFAULT_WEIGHTS_PATH = "my_traffic_system/weights/agcrn_pemsd4_latest.m";

/**
 * 头部参数卡片组件
 *
 * 在页面头部展示单个关键参数的标签和值，采用圆角卡片样式。
 * @param label - 参数标签文字
 * @param value - 参数值文字
 */
function HeaderBadge({
  label,
  value,
}: {
  label: string;
  value: string;
}): JSX.Element {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
      <div className="text-[11px] tracking-[0.22em] text-slate-500">{label}</div>
      <div className="mt-2 text-sm font-medium text-slate-800">{value}</div>
    </div>
  );
}

/**
 * 应用根组件
 *
 * 渲染包含系统标题、描述信息、AI 状态标签和模型参数卡片的页面头部，
 * 以及下方的 TrafficDashboard 主仪表盘。
 */
export function App(): JSX.Element {
  /** AI 引擎运行状态（在线/容灾回退），由 TrafficDashboard 回调更新 */
  const [aiEngineStatus, setAiEngineStatus] = useState<AIEngineStatus>({});
  /** 是否处于容灾回退模式 */
  const isFallbackMode = aiEngineStatus.isFallback === true;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
        <header className="mb-6 rounded-[32px] border border-slate-200 bg-white px-6 py-6 shadow-[0_16px_50px_rgba(15,23,42,0.08)]">
          <div className="grid gap-5 xl:grid-cols-[minmax(0,1.3fr)_420px]">
            <div className="space-y-4">
              <div className="space-y-2">
                <h1 className="text-2xl font-semibold tracking-tight text-slate-900 sm:text-3xl">
                  基于大数据的城市交通流量预测与决策推演系统
                </h1>
                <p className="max-w-4xl text-sm leading-7 text-slate-600">
                  本系统面向城市交通流量预测任务，围绕 AGCRN 模型构建固定路网场景下的在线推理能力，
                  并结合外部情景参数扰动与大模型辅助决策，展示场景变化对短时交通流量及其疏导策略的影响过程。
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-full border border-sky-200 bg-sky-50 px-3 py-1 text-sm text-sky-700">
                  研究任务：短时交通流量预测
                </span>
                <span className="rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-sm text-emerald-700">
                  推理方式：在线情景推演
                </span>
                <span
                  className={`rounded-full border px-3 py-1 text-sm ${
                    isFallbackMode
                      ? "border-amber-200 bg-amber-50 text-amber-700"
                      : "border-green-200 bg-green-50 text-green-700"
                  }`}
                >
                  {isFallbackMode ? "大模型决策服务：容灾回退" : "大模型决策服务：在线可用"}
                </span>
              </div>

              {isFallbackMode && aiEngineStatus.fallbackReason ? (
                <div className="text-xs text-slate-500">容灾原因：{aiEngineStatus.fallbackReason}</div>
              ) : null}
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <HeaderBadge label="核心模型" value="AGCRN" />
              <HeaderBadge label="实验数据集" value="PEMSD4（旧金山湾区）" />
              <HeaderBadge label="预测目标" value="交通流量（辆/小时）" />
              <HeaderBadge label="部署权重" value="agcrn_pemsd4_latest.m" />
            </div>
          </div>
        </header>

        <TrafficDashboard
          modelName="AGCRN"
          datasetName="PEMSD4"
          weightsPath={DEFAULT_WEIGHTS_PATH}
          onAIEngineStatusChange={setAiEngineStatus}
        />
      </div>
    </div>
  );
}

export default App;
