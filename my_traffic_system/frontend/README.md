# Frontend

这个目录包含系统前端页面、图表组件和接口适配层，服务对象是 `my_traffic_system/api_server.py` 暴露出的 FastAPI 接口。

当前前端目标不是做通用组件库，而是稳定承载答辩和演示主链路：

- 展示系统标题和主线配置
- 调整少量场景参数
- 查看 KPI 与模型评估指标
- 对比历史观测、基准预测和优化后曲线
- 查看路网热点热力图和交通风险预警
- 手动触发 AI 建议
- 追踪最近预测、AI 决策和服务日志

## 关键文件

- `App.tsx`
  页面壳层和头部信息
- `TrafficDashboard.tsx`
  主页面容器，协调预测请求和建议请求
- `ControlPanel.tsx`
  场景参数输入
- `KPIBoard.tsx`
  当前场景下的业务指标卡片
- `RiskAlertPanel.tsx`
  基于 KPI、热点和事件信息展示交通风险等级
- `ModelMetricsPanel.tsx`
  测试集评估指标面板
- `TrafficForecastChart.tsx`
  预测主图
- `TrafficHeatmapPanel.tsx`
  基于后端 `spatial_heatmap` 展示节点热点网格，并支持切换曲线节点
- `HistoryPanel.tsx`
  查询并展示最近预测、AI 决策和服务日志摘要
- `trafficApi.ts`
  `/api/predict`、`/api/llm_decision` 和 `/api/history` 的请求封装
- `chartAdapters.ts`
  后端响应到图表数据的转换
- `types.ts`
  前后端共享的类型定义

## 开发命令

```bash
npm install
npm run dev
```

构建：

```bash
npm run build
```

## 页面数据流

1. 通过 `requestPrediction(...)` 请求后端预测结果
2. 使用 `chartAdapters.ts` 提取当前节点序列
3. 用户手动点击后调用 `requestLlmDecision(...)`
4. 根据 `optimized_adjustments` 或 `optimized_curve` 构建绿色优化曲线
5. 页面更新 KPI、模型指标、风险预警、热力图和图表
6. 调用 `requestHistory(...)` 刷新最近运行记录
