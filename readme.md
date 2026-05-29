# 基于大数据的城市交通流量预测系统

本项目是面向毕业设计答辩的城市交通流量预测系统。系统以 `AGCRN + PEMSD4` 为固定主线，复用 LibCity 的时空预测能力，在此基础上实现在线预测、指标展示、路网热点分析、交通风险预警和 AI 辅助疏导建议。

项目目标不是展示一个通用研究框架，而是交付一套能稳定运行、能解释预测结果、适合现场演示的交通预测应用。

## 系统功能

- 短时交通流量预测：加载已训练 AGCRN 权重，对 PEMSD4 路网数据进行在线推理。
- 预测曲线展示：对比历史观测、模型预测和 AI 优化后的交通流量变化。
- 核心指标看板：展示预测流量、观测参考、平均车速、碳排估算、同比和环比等指标。
- 路网热点热力图：根据预测结果展示高压力节点，并支持点击节点切换主预测曲线。
- 交通风险预警：结合拥堵指数、速度、事件数和热点强度，给出正常、关注、预警、严重四类状态。
- AI 辅助建议：基于预测结果生成交通疏导建议；外部大模型不可用时会自动回退到本地容灾逻辑。
- 多模型支持：支持 AGCRN、DCRNN、STGCN、GWNet 等多种深度学习模型。
- 健康监控：提供健康检查、就绪探针和 Prometheus 指标端点。
- 安全防护：CORS 跨域控制、速率限制、路径遍历防护。

## 技术路线

- 预测模型：`AGCRN`、`DCRNN`、`STGCN`、`GWNet`
- 数据集：`PEMSD4`
- 底层框架：`LibCity`
- 后端服务：`FastAPI` + `structlog` + `httpx`
- 前端页面：`Vite + React + TypeScript + TailwindCSS`
- 本地持久化：`SQLite`，用于记录预测、决策和服务日志
- 容器化部署：`Docker` + `docker-compose`

## 目录结构

```text
.
├── libcity/                 # LibCity 底层框架代码
├── my_traffic_system/       # 本项目主应用
│   ├── api_server.py        # FastAPI 接口服务
│   ├── persistent_inference.py
│   ├── train_flow_model.py
│   ├── model_registry.py    # 模型注册中心
│   ├── config_loader.py     # 配置加载器
│   ├── repository.py        # 持久化层抽象
│   ├── api/                 # API 模块（错误码、数据模型）
│   ├── llm/                 # LLM 模块（提供商、提示词、模拟决策）
│   ├── frontend/            # React 前端页面
│   ├── weights/             # 默认权重与配置快照
│   └── deploy/              # 部署配置（Docker）
├── raw_data/                # 数据集目录，本地放置 PEMSD4
├── test/                    # 自动化测试
└── requirements.txt         # Python 依赖
```

## 数据准备

答辩机本地已放置完整 `PEMSD4` 数据集。若换机运行，需要先准备数据文件。

下载 `PEMSD4` 后放置为以下结构：

```text
raw_data/
  PEMSD4/
    config.json
    PEMSD4.dyna
    PEMSD4.geo
    PEMSD4.rel
```

数据文件较大，不纳入代码提交。具体放置说明见 `raw_data/README.md`。

## 快速运行

### 1. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 2. 启动后端

```bash
uvicorn my_traffic_system.api_server:app --host 0.0.0.0 --port 8000
```

后端接口文档：

```text
http://127.0.0.1:8000/docs
```

### 3. 启动前端

```bash
cd my_traffic_system/frontend
npm install
npm run dev
```

### 4. Windows 一键启动

```powershell
powershell -ExecutionPolicy Bypass -File .\my_traffic_system\start_system.ps1
```

## 主要接口

### `POST /api/predict`

执行交通流量预测，返回预测曲线、实际参考序列、KPI、路网热点和模型评估指标。

### `POST /api/llm_decision`

根据当前拥堵指标和预测序列生成交通疏导建议，返回结构化策略和优化后的预测曲线。

### `GET /api/health`

健康检查端点（liveness probe），返回服务状态和运行时间。

### `GET /api/ready`

就绪探针（readiness probe），检查模型是否已预加载完成。

### `GET /metrics`

Prometheus 指标端点，返回系统、应用和数据库监控指标。

## 训练与权重导出

训练默认模型并导出稳定权重：

```bash
python my_traffic_system/train_flow_model.py --gpu true --gpu_id 0 --max_epoch 30 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

如果已有实验缓存，可基于缓存刷新权重：

```bash
python my_traffic_system/train_flow_model.py --train false --gpu true --gpu_id 0 --exp_id 20260321 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

## 本地配置

AI 建议模块会优先读取环境变量，其次读取本地配置文件：

```text
my_traffic_system/local_settings.json
```

该文件用于保存本地大模型配置和密钥，不提交到代码仓库。示例见：

```text
my_traffic_system/local_settings.example.json
```

详细配置说明见 `my_traffic_system/CONFIG_GUIDE.md`。

## 测试验证

运行主应用相关测试：

```bash
python -m unittest test.test_my_traffic_system_utils
python -m unittest test.test_my_traffic_system_api
```

运行前端构建：

```bash
cd my_traffic_system/frontend
npm run build
```

## 毕设说明

- 系统主线固定为 `AGCRN + PEMSD4`，保证训练、推理和演示流程稳定。
- 路网热点热力图和风险预警面板是预测结果解释层，用于增强答辩展示效果。
- AI 辅助建议是增强功能，不改变交通流量预测主链路。
- `LibCity` 目录保留，因为训练和推理仍依赖其数据处理、模型和执行器能力。
