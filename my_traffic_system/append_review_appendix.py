from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Pt


SOURCE_DOCX = Path(r"C:\Users\27336\Desktop\毕设\初稿\初稿5.docx")
OUTPUT_DOCX = Path(r"C:\Users\27336\Desktop\毕设\初稿\初稿8_按初稿5格式附录版.docx")


APPENDIX_LINES = [
    ("附录：盲审复审补充材料（不纳入原目录）", True, True, 16),
    (
        "说明：以下内容在不改动初稿5原有目录、正文编号、参考文献编号和字段结构的前提下整理，仅作为文末补充说明，供答辩陈述或后续人工摘录使用。",
        False,
        False,
        12,
    ),
    ("一、文献补充建议", True, False, 12),
    (
        "1. 近年高质量综述可优先补充：Jin G, Liang Y, Fang Y, et al. Spatio-Temporal Graph Neural Networks for Predictive Learning in Urban Computing: A Survey[J]. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(10):5388-5408. DOI:10.1109/TKDE.2023.3333824.",
        False,
        False,
        12,
    ),
    (
        "2. 交通预测综述可补充：Tedjopurnomo D A, Bao Z, Zheng B, et al. A Survey on Modern Deep Neural Network for Traffic Prediction: Trends, Methods and Challenges[J]. IEEE Transactions on Knowledge and Data Engineering, 2022, 34(4):1544-1561. DOI:10.1109/TKDE.2020.3001195.",
        False,
        False,
        12,
    ),
    (
        "3. 同类模型与近年工作可补充：Feng J, Du C, Mu Q. Traffic Flow Prediction Based on Federated Learning and Spatio-Temporal Graph Neural Networks[J]. ISPRS International Journal of Geo-Information, 2024, 13(6):210. DOI:10.3390/ijgi13060210；Zhang X, Chen X, Tang H, et al. AdpSTGCN: Adaptive Spatial-Temporal Graph Convolutional Network for Traffic Forecasting[J]. Knowledge-Based Systems, 2024, 301:112295. DOI:10.1016/j.knosys.2024.112295；Zhou Q, Zhang Y, Makridis M A, et al. MoGERNN: An Inductive Traffic Predictor for Unobserved Locations[J]. Transportation Research Part C, 2025, 174:105080. DOI:10.1016/j.trc.2025.105080。",
        False,
        False,
        12,
    ),
    (
        "4. 传统统计基线建议优先采用：Williams B M, Hoel L A. Modeling and Forecasting Vehicular Traffic Flow as a Seasonal ARIMA Process: Theoretical Basis and Empirical Results[J]. Journal of Transportation Engineering, 2003, 129(6):664-672. DOI:10.1061/(ASCE)0733-947X(2003)129:6(664).",
        False,
        False,
        12,
    ),
    ("二、数据库与持久化补充说明", True, False, 12),
    (
        "1. 当前演示版可采用轻量级 SQLite 作为落地数据库，数据库文件可设置为 my_traffic_system/runtime_cache/traffic_system.db，用于保存预测记录、决策记录和服务日志。",
        False,
        False,
        12,
    ),
    (
        "2. prediction_record 表建议字段包括：record_id、created_at、model_name、dataset_name、sample_offset、horizon_steps、cache_hit、request_payload、response_summary；decision_record 表建议字段包括：record_id、created_at、llm_provider、llm_model、is_fallback、request_payload、strategy_text、optimized_adjustments、response_summary；service_log 表建议字段包括：id、created_at、event_type、level、detail。",
        False,
        False,
        12,
    ),
    (
        "3. 物理设计层面建议分别建立 prediction_record(model_name, dataset_name, created_at DESC) 与 decision_record(llm_provider, created_at DESC) 索引，以支持按模型、按时间的追溯查询。",
        False,
        False,
        12,
    ),
    ("三、部署与扩展补充说明", True, False, 12),
    (
        "1. 当前系统宜界定为单机单节点演示版本：浏览器访问前端页面，前端通过 HTTP 调用 FastAPI 服务，FastAPI 再调用常驻推理引擎与固定权重 AGCRN 模型完成预测。",
        False,
        False,
        12,
    ),
    (
        "2. 若需补充工程化方案，可说明后续容器化部署路径：后端使用 Dockerfile.api，前端使用 Dockerfile.frontend，二者通过 docker-compose 编排，并由 Nginx 统一反向代理 /api 请求。",
        False,
        False,
        12,
    ),
    (
        "3. 若需回应“基于大数据”的题目定位，可在答辩中说明：当前已完成面向大规模时空交通数据场景的单节点演示版，未来可扩展为前端网关层、预测服务层、决策服务层和持久化存储层的多服务架构。",
        False,
        False,
        12,
    ),
    ("四、测试补充记录", True, False, 12),
    (
        "1. 在 PEMSD4 测试集上，AGCRN 平均 masked MAE 为 22.318，平均 masked RMSE 为 34.279，平均 masked MAPE 为 16.22%，平均 R² 为 0.9515，平均 EVAR 为 0.9517。",
        False,
        False,
        12,
    ),
    (
        "2. 以 GRU 作为基础深度学习基线时，GRU 平均 masked MAE 为 22.368，平均 masked RMSE 为 36.166，平均 R² 为 0.9419。由此可说明 AGCRN 在平均误差和平均拟合度上优于 GRU。",
        False,
        False,
        12,
    ),
    (
        "3. 本地性能补充测试可写为：冷启动首次预测约 8195.856 ms；非缓存预测平均响应时间约 112.010 ms，P95 约 120.507 ms；缓存命中平均响应时间约 21.959 ms，P95 约 24.905 ms；5 并发条件下平均响应时间约 415.603 ms，P95 约 512.582 ms。",
        False,
        False,
        12,
    ),
    (
        "4. 情景推演一致性补充测试可写为：当 congestion_index 从 3.0 提升至 6.0、9.0 时，pressure_score 由 0.264821 升至 0.336821、0.408821；对应预测 veh_per_hour 由 1350.175 升至 1393.555、1437.360，而 avg_speed_kmh 由 23.462 降至 23.143、22.823。",
        False,
        False,
        12,
    ),
    (
        "5. 智能决策一致性补充测试可写为：在测试序列 [220, 228, 235, 240, 245, 248] 上，optimized_adjustments 为 [0.98, 0.972, 0.964, 0.956, 0.948, 0.94]，优化后曲线平均值由 236.000 降至 226.429，平均降幅约 4.055%。",
        False,
        False,
        12,
    ),
    (
        "6. 自动化测试补充记录可写为：基于 unittest 与 FastAPI TestClient 的 7 项用例全部通过，覆盖字段校验、缓存命中、接口返回结构、数据库 schema 和智能决策返回值等关键点。",
        False,
        False,
        12,
    ),
    ("五、答辩时建议坚持的边界表述", True, False, 12),
    (
        "1. 降雨量、活动密集度和拥堵参数不直接参与 AGCRN 训练，而是在在线推理阶段参与场景构造和输入窗口扰动，因此该模块应表述为“在线场景推演”，而不是“重新训练后的泛化验证”。",
        False,
        False,
        12,
    ),
    (
        "2. 智能决策模块输出的是策略建议和优化系数，绿色优化曲线属于基于建议系数的策略推演结果，而非真实交通管控实施后的实测结果。",
        False,
        False,
        12,
    ),
    (
        "3. 当前系统已形成“离线训练—权重导出—常驻推理—接口调用—前端展示—辅助决策”的完整闭环，满足本科毕业设计演示要求；但若严格对应“大数据平台”定位，仍应诚实说明当前实现属于单节点演示版本。",
        False,
        False,
        12,
    ),
    (
        "附录说明：如需将以上内容并入正文，建议由作者按学校格式要求择要人工摘录，不建议直接覆盖原目录结构、原参考文献编号和原有字段。",
        False,
        False,
        12,
    ),
]


def _set_run_font(run, size_pt: int, bold: bool) -> None:
    run.bold = bold
    run.font.size = Pt(size_pt)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def main() -> None:
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(f"Source thesis file not found: {SOURCE_DOCX}")

    shutil.copy2(SOURCE_DOCX, OUTPUT_DOCX)
    doc = Document(OUTPUT_DOCX)

    body_style = doc.styles["Body Text"]

    page_break_paragraph = doc.add_paragraph(style=body_style)
    page_break_paragraph.add_run().add_break(WD_BREAK.PAGE)

    for text, bold, center, size in APPENDIX_LINES:
        paragraph = doc.add_paragraph(style=body_style)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        run = paragraph.add_run(text)
        _set_run_font(run, size, bold)

    doc.save(OUTPUT_DOCX)


if __name__ == "__main__":
    main()
