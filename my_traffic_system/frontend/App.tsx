/** @file 应用根组件 — 渲染系统头部与 TrafficDashboard 主仪表盘 */

import React, { useState } from "react";

import { TrafficDashboard } from "./TrafficDashboard";
import { importDataset } from "./trafficApi";
import type { AIEngineStatus, TrafficModelName } from "./types";

/** 模型名称到默认权重文件路径的映射 */
const MODEL_WEIGHTS_MAP: Record<TrafficModelName, string> = {
  AGCRN: "my_traffic_system/weights/agcrn_pemsd4_latest.m",
  DCRNN: "my_traffic_system/weights/dcrnn_pemsd4_latest.m",
  STGCN: "my_traffic_system/weights/stgcn_pemsd4_latest.m",
  GWNet: "my_traffic_system/weights/gwnet_pemsd4_latest.m",
};

/** 模型中文名称映射 */
const MODEL_LABELS: Record<TrafficModelName, string> = {
  AGCRN: "AGCRN（自适应图卷积循环）",
  DCRNN: "DCRNN（扩散卷积循环）",
  STGCN: "STGCN（时空图卷积）",
  GWNet: "GWNet（Graph WaveNet）",
};

/** 头部参数卡片，展示单个关键参数（标签 + 值） */
function HeaderBadge({ label, value }: { label: string; value: string }): JSX.Element {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
      <div className="text-[11px] tracking-[0.22em] text-slate-500">{label}</div>
      <div className="mt-2 text-sm font-medium text-slate-800">{value}</div>
    </div>
  );
}

/** 数据集导入面板：点击 "+" 展开内联表单，支持上传 .geo / .rel / .dyna 文件 */
function DatasetImportPanel({
  onImported,
}: {
  onImported: (name: string) => void;
}): JSX.Element {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [geoFile, setGeoFile] = useState<File | null>(null);
  const [relFile, setRelFile] = useState<File | null>(null);
  const [dynaFile, setDynaFile] = useState<File | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "done" | "error">("idle");
  const [msg, setMsg] = useState("");

  const canSubmit = name.trim() && geoFile && relFile && dynaFile && status !== "loading";

  async function handleSubmit() {
    if (!canSubmit) return;
    setStatus("loading");
    setMsg("正在上传...");
    try {
      const res = await importDataset({
        dataset_name: name.trim(),
        geo_file: geoFile!,
        rel_file: relFile!,
        dyna_file: dynaFile!,
      });
      setStatus("done");
      setMsg(`已导入 ${res.dataset_name}（${res.line_counts.dyna ?? "?"} 行数据）`);
      onImported(res.dataset_name);
    } catch (err: unknown) {
      setStatus("error");
      setMsg(err instanceof Error ? err.message : String(err));
    }
  }

  function reset() {
    setName("");
    setGeoFile(null);
    setRelFile(null);
    setDynaFile(null);
    setStatus("idle");
    setMsg("");
  }

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="absolute -top-1.5 -right-1.5 flex h-5 w-5 items-center justify-center rounded-full border border-slate-300 bg-white text-[11px] text-slate-400 shadow-sm transition hover:border-slate-400 hover:text-slate-600"
        title="导入数据集"
      >
        +
      </button>

      {open && (
        <div className="absolute top-full right-0 z-50 mt-2 w-80 rounded-xl border border-slate-200 bg-white p-4 shadow-lg">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-medium text-slate-700">导入自定义数据集</span>
            <button
              type="button"
              onClick={() => { setOpen(false); reset(); }}
              className="text-slate-400 hover:text-slate-600"
            >
              <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>

          <label className="mb-2 block">
            <span className="text-[11px] text-slate-500">数据集名称</span>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="例如 PEMSD8"
              className="mt-0.5 block w-full rounded-md border border-slate-300 px-2 py-1 text-xs text-slate-700 outline-none focus:border-sky-400 focus:ring-1 focus:ring-sky-400"
            />
          </label>

          <div className="mb-3 space-y-1.5">
            {[
              { label: ".geo 节点文件", file: geoFile, set: setGeoFile },
              { label: ".rel 关系文件", file: relFile, set: setRelFile },
              { label: ".dyna 序列文件", file: dynaFile, set: setDynaFile },
            ].map(({ label, file, set }) => (
              <div key={label} className="flex items-center gap-2">
                <label className="flex-1 cursor-pointer truncate rounded-md border border-dashed border-slate-300 px-2 py-1 text-center text-[11px] text-slate-500 transition hover:border-sky-400 hover:text-sky-600">
                  {file ? file.name : label}
                  <input
                    type="file"
                    className="hidden"
                    accept=".csv,.txt,.geo,.rel,.dyna"
                    onChange={(e) => set(e.target.files?.[0] ?? null)}
                  />
                </label>
              </div>
            ))}
          </div>

          <button
            type="button"
            disabled={!canSubmit}
            onClick={handleSubmit}
            className="w-full rounded-md bg-sky-600 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-sky-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {status === "loading" ? "导入中..." : "开始导入"}
          </button>

          {msg && (
            <p className={`mt-2 text-[11px] ${status === "error" ? "text-red-500" : status === "done" ? "text-emerald-600" : "text-slate-500"}`}>
              {msg}
            </p>
          )}
        </div>
      )}
    </>
  );
}

/** 应用根组件 */
export function App(): JSX.Element {
  const [aiEngineStatus, setAiEngineStatus] = useState<AIEngineStatus>({});
  const [activeDataset, setActiveDataset] = useState("PEMSD4（旧金山湾区）");
  const [selectedModel, setSelectedModel] = useState<TrafficModelName>("AGCRN");
  const isFallbackMode = aiEngineStatus.isFallback === true;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
        {/* 系统头部 */}
        <header className="mb-6 rounded-[32px] border border-slate-200 bg-white px-6 py-6 shadow-[0_16px_50px_rgba(15,23,42,0.08)]">
          <div className="grid gap-5 xl:grid-cols-[minmax(0,1.3fr)_420px]">
            <div className="space-y-4">
              <div className="space-y-2">
                <h1 className="text-2xl font-semibold tracking-tight text-slate-900 sm:text-3xl">
                  基于大数据的城市交通流量预测与决策推演系统
                </h1>
                <p className="max-w-4xl text-sm leading-7 text-slate-600">
                  本系统面向城市交通流量预测任务，围绕 AGCRN / DCRNN / STGCN / GWNet 多模型构建固定路网场景下的在线推理能力，
                  并结合外部情景参数扰动与大模型辅助决策，展示场景变化对短时交通流量及其疏导策略的影响过程。
                </p>
              </div>

              {/* 状态标签 */}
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

              {isFallbackMode && aiEngineStatus.fallbackReason && (
                <div className="text-xs text-slate-500">容灾原因：{aiEngineStatus.fallbackReason}</div>
              )}
            </div>

            {/* 参数卡片 */}
            <div className="grid gap-3 sm:grid-cols-2">
              {/* 模型选择器 */}
              <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
                <div className="text-[11px] tracking-[0.22em] text-slate-500">核心模型</div>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value as TrafficModelName)}
                  className="mt-2 block w-full rounded-md border border-slate-200 bg-white py-1.5 text-sm font-medium text-slate-800 outline-none transition focus:border-sky-400 focus:ring-1 focus:ring-sky-400"
                >
                  {Object.entries(MODEL_LABELS).map(([key, label]) => (
                    <option key={key} value={key}>{label}</option>
                  ))}
                </select>
              </div>
              <div className="relative rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
                <div className="text-[11px] tracking-[0.22em] text-slate-500">实验数据集</div>
                <div className="mt-2 text-sm font-medium text-slate-800">{activeDataset}</div>
                <DatasetImportPanel onImported={(dsName) => setActiveDataset(dsName)} />
              </div>
              <HeaderBadge label="预测目标" value="交通流量（辆/小时）" />
              <HeaderBadge label="部署权重" value={MODEL_WEIGHTS_MAP[selectedModel].split("/").pop() ?? ""} />
            </div>
          </div>
        </header>

        {/* 主仪表盘 */}
        <TrafficDashboard
          modelName={selectedModel}
          datasetName="PEMSD4"
          weightsPath={MODEL_WEIGHTS_MAP[selectedModel]}
          onAIEngineStatusChange={setAiEngineStatus}
        />
      </div>
    </div>
  );
}

export default App;
