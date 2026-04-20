export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue };
export type NumericTensor =
  | number
  | number[]
  | number[][]
  | number[][][]
  | number[][][][];

export type TrafficModelName = "AGCRN";

export interface TrafficContextState {
  congestion_index: number;
  avg_speed_kmh: number;
  queue_length: number;
  intersection_saturation: number;
  incident_count: number;
  peak_period: string;
  hotspots: string[];
}

export interface EnvironmentParamsState {
  rainfall_mm: number;
  large_event_density: number;
}

export interface TrafficPredictRequest {
  model_name: TrafficModelName;
  weights_path: string;
  dataset_name?: string;
  config_json_path?: string;
  generator_params?: Record<string, JsonValue>;
  traffic_context?: TrafficContextState | Record<string, JsonValue>;
  runtime_overrides?: Record<string, JsonValue>;
  runtime_dataset_name?: string;
  sample_offset?: number;
  horizon_steps?: number;
  single_step?: boolean;
  keep_runtime_dataset?: boolean;
}

export interface KpiSnapshot {
  veh_per_hour: number;
  avg_speed_kmh: number;
  carbon_emission_kg_per_h: number;
  yoy_rate: number;
  mom_rate: number;
  actual_veh_per_hour: number;
  previous_veh_per_hour: number;
  pressure_score: number;
}

export interface SpatialHeatmapCell {
  node_index: number;
  node_id: string;
  row: number;
  col: number;
  observed_flow: number;
  actual_flow: number;
  predicted_flow: number;
  delta_flow: number;
  pressure: number;
  attention_score: number;
  hotspot_score: number;
  scenario_pressure_score: number;
}

export interface ModelMetricSet {
  masked_mae?: number | null;
  masked_rmse?: number | null;
  masked_mape?: number | null;
  r2?: number | null;
  evar?: number | null;
}

export interface ModelMetricsSummary {
  source_csv: string;
  num_horizons: number;
  averages: ModelMetricSet;
  last_horizon: ModelMetricSet;
  note?: string;
}

export interface TrafficPredictResponse {
  success: boolean;
  service_mode: string;
  cache_hit: boolean;
  model_name: TrafficModelName;
  dataset_name: string;
  weights_path: string;
  weights_format: string;
  runtime_dataset_name?: string;
  runtime_dataset_dir?: string | null;
  single_step: boolean;
  prediction_timestamps: string[];
  input_window_timestamps: string[];
  num_nodes: number;
  output_dim: number;
  predictions: NumericTensor;
  actual_series?: NumericTensor | null;
  historical_input_series?: NumericTensor | null;
  kpi_snapshot?: KpiSnapshot | null;
  spatial_heatmap?: SpatialHeatmapCell[];
  hotspot_labels?: string[];
  scenario_profile?: Record<string, number>;
  model_metrics?: ModelMetricsSummary | null;
}

export interface LLMDecisionRequest {
  congestion_metrics: TrafficContextState | Record<string, JsonValue>;
  predicted_series?: number[] | number[][] | number[][][];
  horizon_steps?: number;
  include_prompt_preview?: boolean;
}

export interface StructuredStrategy {
  command_level: "green" | "yellow" | "orange" | "red" | string;
  strategy_summary: string;
  action_plan: string[];
  public_guidance: string[];
  risk_controls: string[];
  score?: number;
}

export interface AIEngineStatus {
  isFallback?: boolean;
  fallbackReason?: string;
}

export interface LLMDecisionResponse {
  success: boolean;
  llm_provider: string;
  llm_model: string;
  api_key_configured: boolean;
  is_fallback?: boolean;
  fallback_reason?: string;
  strategy_text: string;
  structured_strategy: StructuredStrategy;
  optimized_adjustments: number[];
  optimized_curve: NumericTensor | null;
  recharts_hint: {
    line_name: string;
    line_color: string;
    formula: string;
  };
  prompt_preview?: {
    system_prompt: string;
    user_prompt: string;
  };
}

export interface TrafficChartPoint {
  index: number;
  timestamp: string;
  timeLabel: string;
  actualTraffic?: number;
  prediction: number;
  originalPrediction: number;
  aiOptimizedPrediction?: number;
  aiOptimized?: number;
  adjustment?: number;
}

export interface ChartBuildOptions {
  nodeIndex?: number;
  featureIndex?: number;
  fallbackTimestamps?: string[];
  actualSeries?: number[];
}

export interface RechartsLineDefinition {
  dataKey: keyof TrafficChartPoint | string;
  name: string;
  stroke: string;
  strokeWidth: number;
  dot?: boolean;
}

export interface PredictionDecisionBundle {
  predictResponse: TrafficPredictResponse;
  llmDecisionResponse?: LLMDecisionResponse;
  nodeSeries: number[];
  optimizedSeries?: number[];
  chartData: TrafficChartPoint[];
}
