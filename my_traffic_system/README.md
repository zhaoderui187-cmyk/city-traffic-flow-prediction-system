# Traffic Flow Forecasting System

`my_traffic_system/` 是当前仓库真正的项目主线，负责把底层 `LibCity` 能力封装成一套可演示、可部署、可继续开发的城市交通流量预测系统。

当前固定主线如下：

- 任务：交通流量预测
- 模型：`AGCRN`
- 数据集：`PEMSD4`
- 后端：FastAPI
- 前端：Vite + React + TypeScript
- 可选增强：LLM 辅助建议模块

系统设计上刻意保持主线收敛，避免为了“通用研究框架”牺牲演示稳定性。训练、推理、接口和页面都围绕 `AGCRN + PEMSD4` 这一条交付路径组织。

## 目录说明

- `api_server.py`
  FastAPI 服务入口，提供 `/api/predict`、`/api/llm_decision` 和 `/api/history`
- `persistent_inference.py`
  常驻推理引擎，负责模型复用、场景扰动和结果缓存
- `persistence.py`
  SQLite 持久化，记录预测、决策和服务日志
- `data_generator.py`
  补充演示用的模拟交通数据生成器
- `engine/`
  对 LibCity 的训练、数据、模型和执行器做项目化适配
- `frontend/`
  项目前端页面和接口适配层
- `weights/`
  默认稳定权重和配置快照
- `deploy/`
  Docker 与 nginx 部署文件
- `runtime_cache/`
  运行缓存目录，本地保留，不提交产物

## 快速启动

### 1. 准备 PEMSD4 数据集

完整数据集不随 GitHub 仓库提交。请先从 LibCity 官方数据集入口下载 `PEMSD4`，并放到仓库根目录的 `raw_data/PEMSD4/` 下。

下载入口：

- Google Drive: https://drive.google.com/drive/folders/1g5v2Gq1tkOq8XO0HDCZ9nOTtRpB6-gPe?usp=sharing
- 百度网盘: https://pan.baidu.com/s/1qEfcXBO-QwZfiT0G3IYMpQ ，提取码：`1231`

放置完成后应包含：

```text
raw_data/
  PEMSD4/
    config.json
    PEMSD4.dyna
    PEMSD4.geo
    PEMSD4.rel
```

如果缺少这些文件，在线推理和训练都会失败。完整说明见仓库根目录的 `raw_data/README.md`。

### 2. 安装 Python 依赖

在仓库根目录执行：

```bash
pip install -r requirements.txt
```

### 3. 启动后端

启动后端：

```bash
uvicorn my_traffic_system.api_server:app --host 0.0.0.0 --port 8000
```

### 4. 启动前端

启动前端：

```bash
cd my_traffic_system/frontend
npm install
npm run dev
```

后端文档：

- `http://127.0.0.1:8000/docs`

Windows 本地可直接一键启动：

```powershell
powershell -ExecutionPolicy Bypass -File .\my_traffic_system\start_system.ps1
```

## 训练与评估

训练并导出默认稳定权重：

```bash
python my_traffic_system/train_flow_model.py --gpu true --gpu_id 0 --max_epoch 30 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

基于已有实验缓存刷新导出权重：

```bash
python my_traffic_system/train_flow_model.py --train false --gpu true --gpu_id 0 --exp_id 20260321 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

## 接口说明

### `POST /api/predict`

用于在线交通流量推理。主要返回字段包括：

- `predictions`
- `actual_series`
- `historical_input_series`
- `kpi_snapshot`
- `spatial_heatmap`
- `model_metrics`

### `POST /api/llm_decision`

基于当前拥堵指标和预测结果生成辅助建议。主要返回字段包括：

- `strategy_text`
- `structured_strategy`
- `optimized_adjustments`
- `optimized_curve`

如果没有可用的外部 LLM 配置，后端会自动回退到本地 mock 决策逻辑，保证演示主链路不被阻断。

### `GET /api/history?limit=12`

用于查询最近的系统运行摘要。主要返回字段包括：

- `prediction_records`
- `decision_records`
- `service_logs`

接口只返回摘要信息，不暴露完整请求 payload，便于前端展示最近预测、AI 决策和服务状态。

## 本地配置

本地配置示例文件：

- `my_traffic_system/local_settings.example.json`

实际演示机可以保留本地文件：

- `my_traffic_system/local_settings.json`

这个文件只作为本地配置使用，不应纳入版本控制。项目会优先读取环境变量，其次读取本地配置文件。

## 说明

- 本目录已经移除论文正文、论文清单、文档修订脚本和配图产物。
- 当前仓库保留的是项目代码，而不是论文加工过程。
- AI 建议是增强功能，不改变“交通流量预测”作为项目核心任务的定位。
