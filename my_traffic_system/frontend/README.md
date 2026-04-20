# Frontend Adapter Layer

This folder contains a standalone frontend integration layer for the FastAPI
service in `my_traffic_system/api_server.py`.

## Files

- `types.ts`: request/response types and Recharts point schema
- `trafficApi.ts`: fetch wrappers for `/api/predict` and `/api/llm_decision`
- `chartAdapters.ts`: backend response normalization and chart data builders
- `TrafficForecastChart.tsx`: example Recharts line chart component
- `index.ts`: barrel exports

## Suggested usage flow

1. Call `requestPrediction(...)`
2. Extract the selected node series from the prediction response
3. Call `requestLlmDecision(...)` or `requestPredictionAndDecision(...)`
4. Build Recharts data via `buildTrafficChartData(...)`
5. Render `TrafficForecastChart`

## Expected chart fields

Each chart row uses this shape:

```ts
{
  index: number;
  timestamp: string;
  timeLabel: string;
  prediction: number;
  originalPrediction: number;
  aiOptimizedPrediction?: number;
  adjustment?: number;
}
```

The green line should read `aiOptimizedPrediction`.

If the backend only returns `optimized_adjustments`, the frontend can also
rebuild the green line locally with `applyAdjustmentsToSeries(...)`.
