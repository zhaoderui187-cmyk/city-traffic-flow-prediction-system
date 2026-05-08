# 基于大数据的城市交通流量预测系统

这个仓库当前交付的主体，不再是“论文工作目录”，而是一套可运行的交通流量预测项目。

项目底层复用 `LibCity` 的时空预测能力，上层围绕固定主线 `AGCRN + PEMSD4` 提供训练、在线推理、前端可视化和可选的 AI 辅助建议能力，适合毕业设计演示、课程项目展示和后续二次开发。

## 项目定位

- 主任务：短时交通流量预测
- 默认模型：`AGCRN`
- 默认数据集：`PEMSD4`
- 后端：FastAPI
- 前端：Vite + React + TypeScript + TailwindCSS
- 辅助能力：LLM 建议模块，可关闭或使用 fallback，不影响主预测演示

## 仓库结构

- `my_traffic_system/`
  项目主应用，包括后端接口、在线推理、前端页面、训练脚本和部署文件
- `libcity/`
  作为底层能力复用的 LibCity 框架代码
- `raw_data/`
  数据集目录，默认主线使用 `PEMSD4`
- `test/`
  自动化测试
- `requirements.txt`
  Python 依赖

系统主应用的详细说明见 [`my_traffic_system/README.md`](./my_traffic_system/README.md)。

## 快速开始

### 0. 准备数据集

本项目默认使用 `PEMSD4` 数据集。完整数据文件不随 GitHub 仓库提交，原因是 `PEMSD4.dyna` 约 299 MB，超过 GitHub 普通仓库单文件限制。

请先从 LibCity 官方数据集入口下载 `PEMSD4`：

- Google Drive: https://drive.google.com/drive/folders/1g5v2Gq1tkOq8XO0HDCZ9nOTtRpB6-gPe?usp=sharing
- 百度网盘: https://pan.baidu.com/s/1qEfcXBO-QwZfiT0G3IYMpQ ，提取码：`1231`

下载并解压后放到：

```text
raw_data/
  PEMSD4/
    config.json
    PEMSD4.dyna
    PEMSD4.geo
    PEMSD4.rel
```

更详细的说明见 [`raw_data/README.md`](./raw_data/README.md)。如果 clone 项目后直接运行但报数据缺失，优先检查这里。

### 1. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 2. 启动后端

```bash
uvicorn my_traffic_system.api_server:app --host 0.0.0.0 --port 8000
```

接口文档默认地址：

- `http://127.0.0.1:8000/docs`

### 3. 启动前端

```bash
cd my_traffic_system/frontend
npm install
npm run dev
```

### 4. 一键启动

Windows 本地演示可直接使用：

```powershell
powershell -ExecutionPolicy Bypass -File .\my_traffic_system\start_system.ps1
```

## 训练与权重导出

训练默认主线并导出稳定权重：

```bash
python my_traffic_system/train_flow_model.py --gpu true --gpu_id 0 --max_epoch 30 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

如果已经有实验缓存，也可以直接基于已有实验刷新导出权重：

```bash
python my_traffic_system/train_flow_model.py --train false --gpu true --gpu_id 0 --exp_id 20260321 --dataset PEMSD4 --model AGCRN --export_weights_path my_traffic_system/weights/agcrn_pemsd4_latest.m
```

## 本地配置

LLM 相关密钥和本地配置不应提交到仓库。

- 示例文件：`my_traffic_system/local_settings.example.json`
- 本地实际配置：`my_traffic_system/local_settings.json`

项目代码会优先读取环境变量，其次读取本地 `local_settings.json`。答辩或演示时，保留本地配置即可，不需要现场手动输入 key。

## 测试

可先运行和主应用直接相关的测试：

```bash
python -m unittest test.test_my_traffic_system_utils
python -m unittest test.test_my_traffic_system_api
```

## 说明

- 本仓库已经移除论文正文、配图脚本、docx 解包目录和截图产物，保持代码仓库只承载项目本身。
- `LibCity` 目录保留，是因为当前系统训练与推理仍然依赖其底层数据和模型能力。
- AI 建议模块属于可选增强层，不是交通流量预测主链路本身。
