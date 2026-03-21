import React, { useState } from "react";

import { TrafficDashboard } from "./TrafficDashboard";
import type { AIEngineStatus } from "./types";

const DEFAULT_WEIGHTS_PATH = "my_traffic_system/weights/agcrn_pemsd4_latest.m";

function HeaderBadge({
  label,
  value,
}: {
  label: string;
  value: string;
}): JSX.Element {
  return (
    <div className="rounded-2xl border border-slate-700 bg-slate-950/80 px-4 py-3">
      <div className="text-[11px] tracking-[0.22em] text-slate-500">{label}</div>
      <div className="mt-2 text-sm font-medium text-slate-100">{value}</div>
    </div>
  );
}

export function App(): JSX.Element {
  const [aiEngineStatus, setAiEngineStatus] = useState<AIEngineStatus>({});
  const isFallbackMode = aiEngineStatus.isFallback === true;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
        <header className="mb-6 rounded-[32px] border border-slate-800 bg-slate-900/95 px-6 py-6 shadow-[0_20px_80px_rgba(15,23,42,0.35)]">
          <div className="grid gap-5 xl:grid-cols-[minmax(0,1.3fr)_420px]">
            <div className="space-y-4">
              <div className="space-y-2">
                <h1 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
                  基于大数据的城市交通流量预测与决策推演系统
                </h1>
                <p className="max-w-4xl text-sm leading-7 text-slate-300">
                  本系统面向城市交通流量预测任务，基于 LibCity 框架下的 AGCRN 模型实现固定路网场景的在线推理，
                  并结合外部情景参数扰动与大模型辅助决策，展示场景变化对短时交通流量及其疏导策略的影响过程。
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-full border border-sky-500/20 bg-sky-500/10 px-3 py-1 text-sm text-sky-300">
                  研究任务：短时交通流量预测
                </span>
                <span className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1 text-sm text-emerald-300">
                  推理方式：在线情景推演
                </span>
                <span
                  className={`rounded-full border px-3 py-1 text-sm ${
                    isFallbackMode
                      ? "border-yellow-400/20 bg-yellow-400/10 text-yellow-300"
                      : "border-green-400/20 bg-green-400/10 text-green-300"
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
              <HeaderBadge label="预测目标" value="交通流量（Veh/h）" />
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
