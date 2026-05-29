/**
 * @file 类型定义文件
 *
 * 本文件定义了交通流量预测与决策推演系统前端所需的全部 TypeScript 类型，
 * 包括：JSON 通用类型、张量类型、请求/响应接口、图表数据点类型等。
 * 所有组件和 API 客户端均依赖此文件中导出的类型。
 */

/** JSON 基本标量类型：字符串、数字、布尔值或 null */
export type JsonPrimitive = string | number | boolean | null;
/** JSON 值类型：可以是标量、数组或嵌套对象（递归定义） */
export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue };
/** 多维数值张量，支持 0-4 维，用于表示模型的预测输出与观测序列 */
export type NumericTensor =
  | number
  | number[]
  | number[][]
  | number[][][]
  | number[][][][];

/** 支持的交通预测模型名称枚举（支持 AGCRN / DCRNN / STGCN / GWNet 四种模型） */
export type TrafficModelName = "AGCRN" | "DCRNN" | "STGCN" | "GWNet";
/** 风险预警等级：正常 / 关注 / 预警 / 严重 */
export type RiskAlertLevel = "normal" | "watch" | "warning" | "critical";

/** 交通运行状态上下文，描述当前路网的整体交通态势 */
export interface TrafficContextState {
  /** 综合拥堵指数，取值 0-10，数值越大越拥堵 */
  congestion_index: number;
  /** 区域平均车速（公里/小时） */
  avg_speed_kmh: number;
  /** 关键路口平均排队长度（辆） */
  queue_length: number;
  /** 交叉口饱和度，>1 表示过饱和 */
  intersection_saturation: number;
  /** 当前区域内交通事件（事故/施工）数量 */
  incident_count: number;
  /** 当前时段类型标识符（如 morning_peak / evening_peak） */
  peak_period: string;
  /** 当前关注的交通热点区域名称列表 */
  hotspots: string[];
}

/** 外部环境扰动参数，用于模拟天气和大型活动对交通的影响 */
export interface EnvironmentParamsState {
  /** 降雨量（毫米），影响驾驶行为和通行能力 */
  rainfall_mm: number;
  /** 大型活动强度系数，取值 0-1，反映活动对交通的叠加压力 */
  large_event_density: number;
}

/** 向后端发送预测请求的载荷结构 */
export interface TrafficPredictRequest {
  /** 使用的模型名称 */
  model_name: TrafficModelName;
  /** 模型权重文件路径 */
  weights_path: string;
  /** 数据集名称（可选） */
  dataset_name?: string;
  /** 预处理配置文件路径（可选） */
  config_json_path?: string;
  /** 外部扰动生成器参数（可选） */
  generator_params?: Record<string, JsonValue>;
  /** 交通上下文状态（可选） */
  traffic_context?: TrafficContextState | Record<string, JsonValue>;
  /** 运行时覆盖参数（可选） */
  runtime_overrides?: Record<string, JsonValue>;
  /** 运行时数据集名称（可选） */
  runtime_dataset_name?: string;
  /** 起始样本偏移量（可选） */
  sample_offset?: number;
  /** 预测步长（可选） */
  horizon_steps?: number;
  /** 是否单步预测（可选） */
  single_step?: boolean;
  /** 是否保留运行时数据集缓存（可选） */
  keep_runtime_dataset?: boolean;
}

/** KPI 关键绩效指标快照，汇总当前预测周期的核心交通指标 */
export interface KpiSnapshot {
  /** 预测流量（辆/小时） */
  veh_per_hour: number;
  /** 平均车速（公里/小时） */
  avg_speed_kmh: number;
  /** 估算碳排放量（千克/小时） */
  carbon_emission_kg_per_h: number;
  /** 同比变化率 */
  yoy_rate: number;
  /** 环比变化率 */
  mom_rate: number;
  /** 实际观测流量（辆/小时） */
  actual_veh_per_hour: number;
  /** 上一周期流量（辆/小时） */
  previous_veh_per_hour: number;
  /** 综合压力评分，取值 0-1 */
  pressure_score: number;
}

/** 空间热力图单元格数据，表示路网中单个节点的交通状态 */
export interface SpatialHeatmapCell {
  /** 节点在张量中的索引位置 */
  node_index: number;
  /** 节点的可读标识符 */
  node_id: string;
  /** 热力图中的行位置 */
  row: number;
  /** 热力图中的列位置 */
  col: number;
  /** 经度（地理坐标，可选） */
  lon?: number | null;
  /** 纬度（地理坐标，可选） */
  lat?: number | null;
  /** 观测流量 */
  observed_flow: number;
  /** 实际流量 */
  actual_flow: number;
  /** 预测流量 */
  predicted_flow: number;
  /** 预测与实际的流量差值 */
  delta_flow: number;
  /** 节点压力指标 */
  pressure: number;
  /** 注意力权重评分 */
  attention_score: number;
  /** 热点评分，用于热力图颜色映射 */
  hotspot_score: number;
  /** 情景叠加后的压力评分 */
  scenario_pressure_score: number;
}

/** 单组模型评估指标集合（掩码版本，避免零值干扰 MAPE） */
export interface ModelMetricSet {
  /** 掩码平均绝对误差 */
  masked_mae?: number | null;
  /** 掩码均方根误差 */
  masked_rmse?: number | null;
  /** 掩码平均绝对百分比误差 */
  masked_mape?: number | null;
  /** 决定系数 R² */
  r2?: number | null;
  /** 解释方差比 EVAR */
  evar?: number | null;
}

/** 模型评估指标汇总，包含各步长均值和末步值 */
export interface ModelMetricsSummary {
  /** 评估结果的来源 CSV 文件路径 */
  source_csv: string;
  /** 评估的预测步长数量 */
  num_horizons: number;
  /** 所有步长的平均指标 */
  averages: ModelMetricSet;
  /** 最后一个预测步长的指标 */
  last_horizon: ModelMetricSet;
  /** 评估说明文字（可选） */
  note?: string;
}

/** 场景感知评估指标，描述当前场景条件下的模型预测表现 */
export interface ScenarioAwareMetrics {
  /** 压力等级分档：低/中/高 */
  pressure_band: "low" | "medium" | "high";
  /** 当前场景压力评分 */
  pressure_score: number;
  /** 当前场景下全局平均绝对误差 */
  global_mae: number;
  /** 当前场景下全局均方根误差 */
  global_rmse: number;
  /** 受影响节点数量 */
  node_count_affected: number;
  /** 场景参数快照 */
  scenario_params_snapshot: Record<string, number | string>;
}

/** 模型预测响应，包含预测张量、KPI、热力图和评估指标等完整结果 */
export interface TrafficPredictResponse {
  /** 请求是否成功 */
  success: boolean;
  /** 预测记录的唯一标识（可选） */
  prediction_record_id?: string;
  /** 服务运行模式 */
  service_mode: string;
  /** 是否命中缓存 */
  cache_hit: boolean;
  /** 使用的模型名称 */
  model_name: TrafficModelName;
  /** 使用的数据集名称 */
  dataset_name: string;
  /** 权重文件路径 */
  weights_path: string;
  /** 权重文件格式 */
  weights_format: string;
  /** 运行时数据集名称（可选） */
  runtime_dataset_name?: string;
  /** 运行时数据集目录（可选） */
  runtime_dataset_dir?: string | null;
  /** 是否为单步预测 */
  single_step: boolean;
  /** 预测时间戳序列 */
  prediction_timestamps: string[];
  /** 输入窗口时间戳序列 */
  input_window_timestamps: string[];
  /** 路网节点数量 */
  num_nodes: number;
  /** 输出特征维度 */
  output_dim: number;
  /** 模型预测张量 */
  predictions: NumericTensor;
  /** 实际观测序列（可选，用于与预测对比） */
  actual_series?: NumericTensor | null;
  /** 历史输入序列（可选，用于回溯展示） */
  historical_input_series?: NumericTensor | null;
  /** KPI 指标快照（可选） */
  kpi_snapshot?: KpiSnapshot | null;
  /** 空间热力图数据（可选） */
  spatial_heatmap?: SpatialHeatmapCell[];
  /** 热点区域标签列表（可选） */
  hotspot_labels?: string[];
  /** 路网边列表，每项为 [origin_node_index, dest_node_index]（可选） */
  network_edges?: number[][];
  /** 情景特征分布（可选） */
  scenario_profile?: Record<string, number>;
  /** 模型评估指标（可选） */
  model_metrics?: ModelMetricsSummary | null;
  /** 场景感知评估指标（可选） */
  scenario_evaluation?: ScenarioAwareMetrics | null;
}

/** 向 LLM 大模型发送决策请求的载荷结构 */
export interface LLMDecisionRequest {
  /** 交通拥堵相关指标数据 */
  congestion_metrics: TrafficContextState | Record<string, JsonValue>;
  /** 预测时间序列数据（可选） */
  predicted_series?: number[] | number[][] | number[][][];
  /** 预测步长（可选） */
  horizon_steps?: number;
  /** 是否在响应中包含提示词预览（可选，调试用） */
  include_prompt_preview?: boolean;
}

/** LLM 返回的结构化交通疏导策略 */
export interface StructuredStrategy {
  /** 响应等级：绿色（正常）、黄色（关注）、橙色（预警）、红色（严重） */
  command_level: "green" | "yellow" | "orange" | "red" | string;
  /** 策略摘要说明 */
  strategy_summary: string;
  /** 具体行动方案列表 */
  action_plan: string[];
  /** 公众引导建议列表 */
  public_guidance: string[];
  /** 风险控制措施列表 */
  risk_controls: string[];
  /** 策略评分（可选） */
  score?: number;
}

/** AI 引擎运行状态，用于指示是否处于容灾回退模式 */
export interface AIEngineStatus {
  /** 是否处于容灾回退模式 */
  isFallback?: boolean;
  /** 容灾回退原因说明 */
  fallbackReason?: string;
}

/** LLM 大模型决策响应，包含策略文本、优化曲线和模型信息 */
export interface LLMDecisionResponse {
  /** 请求是否成功 */
  success: boolean;
  /** 决策记录的唯一标识（可选） */
  decision_record_id?: string;
  /** 使用的 LLM 服务提供商 */
  llm_provider: string;
  /** 使用的 LLM 模型名称 */
  llm_model: string;
  /** API 密钥是否已配置 */
  api_key_configured: boolean;
  /** 是否为容灾回退结果（可选） */
  is_fallback?: boolean;
  /** 容灾回退原因（可选） */
  fallback_reason?: string;
  /** 原始策略文本（非结构化） */
  strategy_text: string;
  /** 结构化策略对象 */
  structured_strategy: StructuredStrategy;
  /** 各步长的优化调整系数 */
  optimized_adjustments: number[];
  /** 优化后的预测曲线张量（可选） */
  optimized_curve: NumericTensor | null;
  /** Recharts 图表渲染提示信息 */
  recharts_hint: {
    /** 曲线名称 */
    line_name: string;
    /** 曲线颜色 */
    line_color: string;
    /** 优化公式描述 */
    formula: string;
  };
  /** 提示词预览（可选，调试用） */
  prompt_preview?: {
    /** 系统提示词 */
    system_prompt: string;
    /** 用户提示词 */
    user_prompt: string;
  };
}

/** 图表中单个数据点，对应一个预测时间步 */
export interface TrafficChartPoint {
  /** 数据点索引 */
  index: number;
  /** 原始时间戳字符串 */
  timestamp: string;
  /** 格式化后的时间标签（用于图表 X 轴显示） */
  timeLabel: string;
  /** 实际观测流量（可选，历史数据才有） */
  actualTraffic?: number;
  /** 模型基准预测流量 */
  prediction: number;
  /** 原始预测值（未调整） */
  originalPrediction: number;
  /** AI 优化后的预测流量（可选） */
  aiOptimizedPrediction?: number;
  /** AI 优化值别名（可选） */
  aiOptimized?: number;
  /** 优化调整系数（可选） */
  adjustment?: number;
}

/** 图表数据构建时的可选配置 */
export interface ChartBuildOptions {
  /** 要提取的节点索引 */
  nodeIndex?: number;
  /** 要提取的特征维度索引 */
  featureIndex?: number;
  /** 回退时间戳列表（当响应中无时间戳时使用） */
  fallbackTimestamps?: string[];
  /** 外部提供的实际观测序列 */
  actualSeries?: number[];
}

/** Recharts 折线图中单条曲线的样式与数据配置 */
export interface RechartsLineDefinition {
  /** 对应数据点中的字段名 */
  dataKey: keyof TrafficChartPoint | string;
  /** 曲线显示名称（图例中使用） */
  name: string;
  /** 曲线颜色 */
  stroke: string;
  /** 曲线宽度 */
  strokeWidth: number;
  /** 是否显示数据点标记 */
  dot?: boolean;
}
