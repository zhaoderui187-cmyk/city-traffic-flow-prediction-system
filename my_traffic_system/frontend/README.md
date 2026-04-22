# Frontend

这个目录包含系统前端页面、图表组件和接口适配层，服务对象是 `my_traffic_system/api_server.py` 暴露出的 FastAPI 接口。

当前前端目标不是做通用组件库，而是稳定承载答辩和演示主链路：

- 展示系统标题和主线配置
- 调整少量场景参数
- 查看 KPI 与模型评估指标
- 对比历史观测、基准预测和优化后曲线
- 手动触发 AI 建议

## 关键文件

- `App.tsx`
  页面壳层和头部信息
- `TrafficDashboard.tsx`
  主页面容器，协调预测请求和建议请求
- `ControlPanel.tsx`
  场景参数输入
- `KPIBoard.tsx`
  当前场景下的业务指标卡片
- `ModelMetricsPanel.tsx`
  测试集评估指标面板
- `TrafficForecastChart.tsx`
  预测主图
- `trafficApi.ts`
  `/api/predict` 和 `/api/llm_decision` 的请求封装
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
5. 页面更新 KPI、模型指标和图表
