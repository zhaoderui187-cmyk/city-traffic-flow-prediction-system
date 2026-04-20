# 基于大数据的城市交通流量预测与决策推演系统

本项目当前主线已经统一为 `AGCRN + PEMSD4`，目标是把时空预测能力、在线情景推演、前端可视分析和基于大模型的交通疏导决策整合成一个可运行的城市交通流量预测系统。

整体实现更偏向“完整系统”而不是“单纯模型训练脚本”：

- 后端使用 FastAPI 暴露预测与决策接口
- 前端使用 Vite + React + TypeScript + TailwindCSS
- 在线推理使用固定路网 `PEMSD4` 与常驻 `AGCRN` 模型
- 支持真实数据集训练，也支持模拟流量数据生成
- 集成通义千问决策链路，并带有失败自动回退 mock

## 1. 当前主线

当前系统默认走下面这条主线：

- 任务类型：交通流量预测
- 模型：`AGCRN`
- 数据集：`PEMSD4`
- 默认稳定权重：`my_traffic_system/weights/agcrn_pemsd4_latest.m`
- 默认稳定配置：`my_traffic_system/weights/agcrn_pemsd4_latest.json`
- 在线推理方式：固定路网 + 常驻模型 + 内存缓存

`STGCN / DCRNN` 兼容接口仍然保留，但它们现在更偏向兼容历史实验，不再是本项目的默认线上主链路。

## 2. 系统能力

### 2.1 交通大数据生成与预处理

文件：

- `my_traffic_system/data_generator.py`

当前已实现：

- 生成具有早晚高峰特征的模拟交通流量序列
- 支持降雨量、活动密集度等环境因子
- 支持导出标准化交通时序数据文件
- 可生成 `.geo`、`.rel`、`.dyna`、`.ext`、`config.json`

说明：

- 这个模块仍然保留，适合做演示、测试和情景数据补充
- 但当前正式训练与在线推理主线已经切换到真实流量数据集 `PEMSD4`

### 2.2 在线流量预测

文件：

- `my_traffic_system/persistent_inference.py`
- `my_traffic_system/api_server.py`

当前已实现：

- 使用固定 `PEMSD4` 路网构建在线推理服务
- 进程启动后常驻加载 `AGCRN` 模型与数据缓存
- 根据环境参数和交通态势动态构造在线推理输入
- 输出未来多个时间步的流量预测结果
- 返回历史输入序列、真实对照序列、KPI 快照、热力图数据
- 对相同请求进行内存缓存，提升重复访问速度

### 2.3 可视化分析前端

目录：

- `my_traffic_system/frontend/`

当前已实现：

- 白色答辩展示页面
- 独立 `ControlPanel` 控制面板
- `KPIBoard` 指标卡片
- Recharts 三线对比图
- D3 空间热力图
- AI 引擎在线/容灾状态显示

### 2.4 基于 LLM 的智能决策助手

接口：

- `POST /api/llm_decision`

当前已实现：

- Prompt Engineering
- 结构化交通疏导方案输出
- `optimized_adjustments` 流量压降系数
- 绿色 AI 优化曲线生成
- 通义千问真实调用
- 网络异常时自动回退到本地 mock
- 日志脱敏，避免直接打印完整 API Key

## 3. 系统结构

```mermaid
flowchart LR
    A["PEMSD4 真实流量数据"] --> B["AGCRN 训练脚本"]
    B --> C["稳定权重导出"]
    C --> D["FastAPI 在线推理服务"]
    E["TrafficGenerator 模拟数据"] --> D
    D --> F["/api/predict"]
    D --> G["/api/llm_decision"]
    F --> H["React 仪表盘"]
    G --> H
    H --> I["KPI / 三线图 / 空间热力图 / AI 策略展示"]
```

## 4. 目录说明

```text
my_traffic_system/
├─ api_server.py                 # FastAPI 服务入口
├─ persistent_inference.py       # AGCRN + PEMSD4 常驻在线推理引擎
├─ train_flow_model.py           # 真实流量训练启动脚本
├─ data_generator.py             # 模拟流量数据生成器
├─ engine/
│  ├─ framework_adapter.py       # 训练与推理公共适配层
│  └─ training_backend.py        # 训练阶段模型/执行器加载封装
├─ runtime_cache/                # 运行期模型缓存与评估结果
├─ weights/
│  ├─ agcrn_pemsd4_latest.m      # 默认稳定权重
│  └─ agcrn_pemsd4_latest.json   # 对应配置快照
├─ frontend/
│  ├─ App.tsx                    # 前端总入口页面
│  ├─ TrafficDashboard.tsx       # 主仪表盘容器
│  ├─ ControlPanel.tsx           # 独立控制面板
│  ├─ KPIBoard.tsx               # KPI 指标展示
│  ├─ TrafficForecastChart.tsx   # 三线预测图
│  ├─ SpatialAttentionHeatmap.tsx# D3 热力图
│  ├─ trafficApi.ts              # 前端 API 适配层
│  └─ package.json               # Vite 前端项目配置
└─ README.md                     # 当前说明文档
```

数据集和缓存相关目录：

- `raw_data/PEMSD4/`
- `my_traffic_system/runtime_cache/`

## 5. 运行环境

### 5.1 后端建议环境

当前已验证通过的后端环境：

- Python `3.10.11`
- PyTorch `2.6.0`
- NumPy `2.2.6`
- pandas `2.3.3`
- FastAPI `0.135.1`
- Uvicorn `0.42.0`

安装依赖：

```bash
pip install -r requirements.txt
```

说明：

- 仓库已做过 `NumPy 2.x` 兼容处理
- 也兼容了部分旧版训练组件的可选依赖导入问题

### 5.2 前端建议环境

- Node.js `18+`
- npm `9+`

安装依赖：

```bash
cd my_traffic_system/frontend
npm install
```

## 6. 数据与权重

### 6.1 真实数据集

当前主数据集：

- `raw_data/PEMSD4`

这是一个真实交通流量数据集，当前系统默认使用它进行训练与在线推理。

### 6.2 默认稳定权重

当前默认权重文件：

- `my_traffic_system/weights/agcrn_pemsd4_latest.m`

对应配置快照：

- `my_traffic_system/weights/agcrn_pemsd4_latest.json`

前端默认会使用这一份权重路径，后端 `/api/predict` 也默认兼容这条主线。

## 7. 训练 AGCRN

### 7.1 开始训练

在仓库根目录执行：

```bash
python my_traffic_system/train_flow_model.py --gpu true --gpu_id 0 --max_epoch 30 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

如果你暂时不使用 GPU，可以改为：

```bash
python my_traffic_system/train_flow_model.py --gpu false --max_epoch 30 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

### 7.2 仅评估并刷新稳定权重

如果缓存模型已经训练完成，可以只做评估并导出稳定权重：

```bash
python my_traffic_system/train_flow_model.py --train false --gpu true --gpu_id 0 --exp_id 20260321 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

### 7.3 训练结果位置

系统训练缓存通常位于内部缓存目录，例如：

- `cache/<exp_id>/model_cache/`
- `cache/<exp_id>/evaluate_cache/`

本系统导出的稳定权重位于：

- `my_traffic_system/weights/agcrn_pemsd4_latest.m`

## 8. 启动后端服务

在仓库根目录执行：

```bash
uvicorn my_traffic_system.api_server:app --host 0.0.0.0 --port 8000
```

启动后可访问：

- API 根服务：`http://127.0.0.1:8000`
- Swagger 文档：`http://127.0.0.1:8000/docs`

### 8.1 后端接口

#### `POST /api/predict`

作用：

- 使用固定 `PEMSD4` 路网进行在线推理
- 根据环境参数和交通态势生成新输入
- 返回预测曲线、真实对照、KPI 和热力图数据

最小请求示例：

```json
{
  "model_name": "AGCRN",
  "weights_path": "my_traffic_system/weights/agcrn_pemsd4_latest.m",
  "dataset_name": "PEMSD4",
  "generator_params": {
    "rainfall_mm": 30,
    "large_event_density": 0.4
  },
  "traffic_context": {
    "congestion_index": 7.2,
    "avg_speed_kmh": 24,
    "queue_length": 180,
    "intersection_saturation": 1.12,
    "incident_count": 1,
    "peak_period": "晚高峰",
    "hotspots": ["中山路", "人民路"]
  }
}
```

#### `POST /api/llm_decision`

作用：

- 接收当前拥堵指标与预测序列
- 调用大模型生成交通疏导策略
- 返回结构化方案与 `optimized_adjustments`
- 支持自动 fallback 到本地 mock

最小请求示例：

```json
{
  "congestion_metrics": {
    "congestion_index": 7.2,
    "avg_speed_kmh": 24,
    "queue_length": 180,
    "intersection_saturation": 1.12,
    "incident_count": 1,
    "peak_period": "晚高峰",
    "hotspots": ["中山路", "人民路"]
  },
  "predicted_series": [1200, 1260, 1310, 1295]
}
```

## 9. 一键启动与停止

为了方便在 Windows 环境下直接运行，本项目额外提供了一组一键启动脚本：

- `my_traffic_system/start_system.ps1`
- `my_traffic_system/stop_system.ps1`
- `my_traffic_system/start_system.bat`
- `my_traffic_system/stop_system.bat`

推荐用法：

```powershell
powershell -ExecutionPolicy Bypass -File .\my_traffic_system\start_system.ps1
```

或者直接双击：

- `my_traffic_system/start_system.bat`

脚本会自动：

- 检查 `python` 和 `npm` 是否可用
- 检查前端依赖是否已安装
- 启动后端 `FastAPI`
- 启动前端 `Vite`
- 在前端就绪后自动打开系统默认浏览器
- 在 `my_traffic_system/logs/` 下生成前后端日志
- 在 `my_traffic_system/logs/service_state.json` 中记录运行状态

默认端口：

- 后端：`8000`
- 前端：`4173`

停止系统：

```powershell
powershell -ExecutionPolicy Bypass -File .\my_traffic_system\stop_system.ps1
```

或者直接双击：

- `my_traffic_system/stop_system.bat`

如果你需要修改端口，也可以这样启动：

```powershell
powershell -ExecutionPolicy Bypass -File .\my_traffic_system\start_system.ps1 -BackendPort 8000 -FrontendPort 4173
```

如果你只想启动服务但暂时不自动打开浏览器，可以使用：

```powershell
powershell -ExecutionPolicy Bypass -File .\my_traffic_system\start_system.ps1 -NoBrowser
```

## 10. 启动前端服务

在前端目录执行：

```bash
cd my_traffic_system/frontend
npm install
npm run dev
```

默认开发地址通常是：

- `http://127.0.0.1:5173`
- 或 Vite 实际分配的端口

说明：

- 前端默认走相对路径 `/api`
- `vite.config.ts` 已配置开发代理到 `http://127.0.0.1:8000`

### 9.1 生产构建

```bash
cd my_traffic_system/frontend
npm run build
```

构建产物位于：

- `my_traffic_system/frontend/dist/`

## 11. 前端界面说明

### 10.1 Header

显示：

- 系统标题
- 当前 AI 引擎在线状态
- 当前主模型与默认权重路径

### 10.2 ControlPanel

支持在线调整：

- 降雨量 `rainfall_mm`
- 活动密集度 `large_event_density`
- 拥堵指数
- 平均车速
- 排队长度
- 路口饱和度
- 事故数量
- 高峰时段

### 10.3 KPIBoard

当前展示：

- 车流量 `Veh/h`
- 平均车速 `km/h`
- 碳排放估算量
- 同比变化率
- 环比变化率
- AI 优化改善幅度
- 当前请求是否命中缓存

### 10.4 图表区域

当前包括：

- Recharts 三线对比图
  - 历史实测
  - 基准预测
  - AI 优化策略
- D3 空间热力图
  - 用于表示城市区域压力与热点分布

## 12. 大模型配置说明

当前后端支持这些配置项：

- `QWEN_API_KEY`
- `QWEN_MODEL`
- `QWEN_API_URL`
- `QWEN_TIMEOUT_SECONDS`
- `QWEN_FORCE_MOCK`

补充说明：

- 当前支持通过本地配置文件或环境变量提供密钥
- 正式部署时，建议移除源码中的默认 Key，改用环境变量或密钥管理服务
- 日志输出已做脱敏处理，不会完整打印 Key

## 13. 已完成的工程化适配

为保证这套系统在当前电脑环境下能直接运行，已经做了这些收口：

- 统一主线到 `AGCRN + PEMSD4`
- 修复训练组件对 `NumPy 2.x` 的旧别名兼容问题
- 修复部分可选依赖导致的导入阻塞问题
- 修复评估阶段部分指标类型兼容问题
- 前端构建升级为标准 `Vite + React + TypeScript`
- 后端推理升级为固定路网的常驻在线推理模式

## 14. 常见问题

### 13.1 为什么第一次预测比较慢？

因为第一次请求需要完成：

- 模型权重加载
- 数据缓存加载
- 推理引擎初始化

后续相同请求会优先命中内存缓存，速度会明显提升。

### 13.2 为什么前端显示 AI 容灾模式？

可能原因：

- 大模型接口网络超时
- API Key 配置错误
- 外部接口返回异常

这时系统会自动回退到本地 mock，保证页面功能不中断。

### 13.3 现在还能不能继续用 STGCN / DCRNN？

可以，但它们不是当前主线。

当前推荐：

- 真实交通流量预测：`AGCRN + PEMSD4`
- 模拟数据与兼容实验：`TrafficGenerator + STGCN/DCRNN`

## 15. 推荐启动顺序

建议按这个顺序运行整个系统：

1. 在仓库根目录安装 Python 依赖
2. 如需更新权重，先训练或评估 `AGCRN + PEMSD4`
3. 启动 FastAPI 后端
4. 启动前端 Vite 服务
5. 打开浏览器进入首页，开始情景推演

## 16. 当前默认访问入口

如果你本机已经按默认端口启动：

- 后端：`http://127.0.0.1:8000`
- 接口文档：`http://127.0.0.1:8000/docs`
- 前端：`http://127.0.0.1:4173`

如果 Vite 端口被占用，请以终端实际输出为准。
