from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.shared import Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


SOURCE_DOCX = Path(r"C:\Users\27336\Desktop\毕设\初稿\初稿6_盲审修改版.docx")
OUTPUT_DOCX = Path(r"C:\Users\27336\Desktop\毕设\初稿\初稿6_按原格式精修版.docx")
MAIN_UI_IMAGE = Path(__file__).resolve().parent / "thesis_figures" / "figure_5_2_ui.png"
DECISION_IMAGE = Path(__file__).resolve().parent / "thesis_figures" / "figure_5_3_enhanced.png"


def is_heading(paragraph: Paragraph) -> bool:
    style_name = paragraph.style.name if paragraph.style else ""
    return style_name.lower().startswith("heading")


def clear_paragraph(paragraph: Paragraph) -> None:
    element = paragraph._element
    for child in list(element):
        if child.tag != qn("w:pPr"):
            element.remove(child)


def set_paragraph_text(paragraph: Paragraph, text: str) -> None:
    clear_paragraph(paragraph)
    if text:
        paragraph.add_run(text)


def insert_paragraph_after(paragraph: Paragraph, text: str, style) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if style is not None:
        new_para.style = style
    if text:
        new_para.add_run(text)
    return new_para


def insert_picture_after(paragraph: Paragraph, image_path: Path, width=None) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if paragraph.style is not None:
        new_para.style = paragraph.style
    if image_path.exists():
        run = new_para.add_run()
        run.add_picture(str(image_path), width=width)
    return new_para


def remove_paragraph(paragraph: Paragraph) -> None:
    element = paragraph._element
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def find_paragraph_index(doc: Document, predicate, start_index: int = 0) -> int:
    for index, paragraph in enumerate(doc.paragraphs[start_index:], start=start_index):
        if predicate(paragraph):
            return index
    raise ValueError("Target paragraph not found.")


def replace_section(doc: Document, heading_text: str, new_paragraphs: list[str]) -> None:
    paragraphs = doc.paragraphs
    start_index = find_paragraph_index(doc, lambda p: p.text.strip() == heading_text)
    end_index = None
    for index in range(start_index + 1, len(paragraphs)):
        if is_heading(paragraphs[index]):
            end_index = index
            break
    if end_index is None:
        end_index = len(paragraphs)

    body_style = paragraphs[start_index + 1].style if start_index + 1 < len(paragraphs) else paragraphs[start_index].style
    for paragraph in list(doc.paragraphs[start_index + 1 : end_index]):
        remove_paragraph(paragraph)

    anchor = doc.paragraphs[start_index]
    for text in new_paragraphs:
        anchor = insert_paragraph_after(anchor, text, body_style)


def replace_reference_block(doc: Document, new_references: list[str]) -> None:
    start_index = find_paragraph_index(doc, lambda p: p.text.strip() == "参考文献：", start_index=350)
    for offset, text in enumerate(new_references, start=1):
        set_paragraph_text(doc.paragraphs[start_index + offset], text)


def replace_media_image(doc: Document, media_name: str, image_path: Path) -> None:
    if not image_path.exists():
        return
    for part in doc.part.related_parts.values():
        if str(getattr(part, "partname", "")) == media_name:
            part._blob = image_path.read_bytes()
            return


def update_table_rows(table: Table, rows: list[list[str]]) -> None:
    while len(table.rows) < len(rows):
        table.add_row()
    for row_index, values in enumerate(rows):
        for col_index, value in enumerate(values):
            table.cell(row_index, col_index).text = value


def main() -> None:
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(f"Source thesis file not found: {SOURCE_DOCX}")

    shutil.copy2(SOURCE_DOCX, OUTPUT_DOCX)
    doc = Document(OUTPUT_DOCX)

    replace_section(
        doc,
        "1.2.2 深度学习与时空预测模型",
        [
            "随着深度学习技术的发展，LSTM、GRU 等循环神经网络被广泛引入交通预测领域[5][6][9][12][16]。这类方法的主要优势在于可以较好地学习时间维度上的非线性依赖关系，相比传统统计模型更适合处理波动较大的交通序列。然而，它们通常把每个监测点视为相互独立的时间序列，难以显式刻画节点之间的空间传播关系。当路网中存在明显的上下游联动和区域扩散效应时，仅依靠时间递归结构往往不足以充分描述真实交通状态。",
            "为弥补循环网络在空间建模上的不足，研究者进一步提出了多种时空图模型。DCRNN[8]通过扩散卷积描述有向路网中的信息传播过程，适合处理具有明显方向性的交通流传播问题；STGCN[19]将图卷积与时间卷积结合，结构规则、训练效率较高，但对预定义邻接矩阵的依赖相对更强；STJGCN[18]强调时空联合关系建模；AdpSTGCN[20]进一步通过多视图自适应图结构增强空间表达能力；AGCRN[21]则通过可学习节点嵌入构造自适应图结构，在不完全依赖人工固定邻接矩阵的前提下学习节点关联强度，更适合处理固定路网下隐含关联复杂、人工邻接难以完整表达的场景。",
            "从论文选型角度看，本文不仅需要模型在测试集上取得稳定指标，还要求模型能够方便地被封装为在线服务并长期驻留在系统中。与单纯的 GRU 基线相比，图模型能够显式利用路网空间关系；与过度依赖人工图结构的方案相比，AGCRN 在固定路网场景下兼顾了空间表达能力与部署复杂度。结合近年综述研究对时空图神经网络发展脉络的总结[2][24]，本文最终选择 AGCRN 作为主模型，并在实验部分以 GRU 循环网络作为基础深度学习基线，用于验证引入自适应图结构后的收益。",
        ],
    )

    replace_section(
        doc,
        "4.2.1 数据设计概述",
        [
            "系统数据设计可以分为四个层次：第一层是原始交通数据层，主要包括 PEMSD4 的 .geo、.rel 与 .dyna 文件，用于描述节点信息、路网关系和时序流量；第二层是训练与评估缓存层，包括标准化后的 npz 缓存文件、训练导出的权重文件和评估 CSV；第三层是在线推理数据层，负责组织请求参数、场景画像、预测结果、KPI 快照和热力图载荷；第四层是业务持久化层，用于记录预测历史、决策建议和服务日志。",
            "与上一版仅给出逻辑数据表不同，当前系统已经补充了轻量级物理存储设计。演示版采用 SQLite 作为本地持久化数据库，数据库文件位于 my_traffic_system/runtime_cache/traffic_system.db，对应建表脚本位于 my_traffic_system/deploy/traffic_system_schema.sql。该方案不额外依赖数据库服务，便于本地答辩环境部署，同时也为后续迁移到 PostgreSQL 或 MySQL 保留了结构基础。",
            "在字段设计上，prediction_record 表包含 record_id、created_at、model_name、dataset_name、sample_offset、horizon_steps、cache_hit、request_payload 和 response_summary 等字段，并建立按模型、数据集和时间倒序查询的索引；decision_record 表包含 record_id、created_at、llm_provider、llm_model、is_fallback、request_payload、strategy_text、optimized_adjustments 和 response_summary；service_log 表用于记录 event_type、level 和 detail 等运行信息。这样一来，论文中的数据设计不再停留在逻辑层，而是与当前系统代码中的持久化实现形成了对应关系。",
        ],
    )

    replace_section(
        doc,
        "4.2.4 接口数据结构设计",
        [
            "接口数据结构设计直接决定前后端联调效率。预测接口 PredictRequest 的核心字段包括：model_name（字符串，当前固定为 AGCRN）、weights_path（字符串，权重文件路径）、config_json_path（可选字符串，配置快照路径）、generator_params（对象，包含 rainfall_mm: float、large_event_density: float、holiday_factor: float 等场景参数）、traffic_context（对象，包含 congestion_index: float、avg_speed_kmh: float、queue_length: int、intersection_saturation: float、incident_count: int、peak_period: string 等上下文参数）、dataset_name（字符串，默认值为 PEMSD4）、sample_offset（整数）以及 horizon_steps（可选整数）和 single_step（布尔值）。",
            "预测接口的返回体至少包含以下字段：prediction_timestamps、input_window_timestamps、predictions、actual_series、historical_input_series、kpi_snapshot、spatial_heatmap、hotspot_labels、scenario_profile 和 model_metrics。其中，当前版本还增加了 prediction_record_id 字段，用于把前端展示结果与 prediction_record 表中的落盘记录一一对应，使后续历史查询和实验复盘具备主键索引基础。",
            "智能决策接口 LLMDecisionRequest 的输入结构则更聚焦于业务解释层，主要包括 congestion_metrics、predicted_series、horizon_steps 和 include_prompt_preview。其输出包括策略文本、优化系数、是否启用回退模式及原因说明，并补充了 decision_record_id 字段，用于标识当前建议记录。由于上述字段已经在 FastAPI 的 Pydantic 模型、前端类型定义和 SQLite 物理表结构中保持一致，因此系统设计在接口约束层面已经具备较好的规范性和可维护性。",
        ],
    )

    replace_section(
        doc,
        "4.4 系统运行与部署设计",
        [
            "当前系统采用单机部署模式，用于满足论文演示与本地测试需求。部署链路可以概括为：浏览器访问前端页面，前端通过 HTTP 调用 FastAPI 服务，FastAPI 再通过常驻推理引擎调用固定权重 AGCRN 模型完成预测；当用户主动请求智能建议时，后端再按需调用外部大模型接口或本地 mock 容灾逻辑。该模式的优点是部署简单、调试方便、便于答辩现场稳定演示。",
            "在此基础上，系统已经补充了较为具体的容器化部署方案。后端服务可通过 my_traffic_system/deploy/Dockerfile.api 构建，前端页面可通过 my_traffic_system/deploy/Dockerfile.frontend 构建，二者由 docker-compose.yml 统一编排，并由 nginx.conf 完成静态资源托管与 /api 反向代理。与此同时，runtime_cache 和 weights 目录可作为容器卷挂载，以保证模型权重和运行记录在容器重建后仍能保留。该设计虽然仍是演示版部署，但已经具备了从本地运行向容器化运行过渡的明确路径。",
            "但从题目中“基于大数据的系统”这一表述出发，论文仍需同时说明该演示部署与未来工程化部署之间的区别。若面向更复杂数据规模和更高并发场景，系统可进一步拆分为前端网关层、预测服务层、决策服务层和持久化存储层，并在现有容器化方案基础上补充负载均衡、数据库独立部署和异步任务队列。这样既如实反映当前实现边界，也给出了面向大数据场景的可扩展技术路线。",
        ],
    )

    replace_section(
        doc,
        "5.2 后端预测接口实现",
        [
            "后端核心文件为 my_traffic_system/api_server.py。该文件通过 FastAPI 定义预测接口与智能决策接口，并负责组织配置快照、模型指标、场景参数和推理结果。预测请求首先由 PredictRequest 模型完成字段校验与默认值填充，避免前端直接把不完整或类型不一致的参数送入推理层。与此同时，后端通过 _load_optional_config_json 和 _flatten_config 两个步骤将权重快照中的模型配置与运行时覆盖参数合并，保证训练阶段与在线阶段使用的关键超参数保持一致。",
            "在返回结果组织上，后端不仅输出预测序列，还同步读取 evaluate_cache 中的评估 CSV，自动整理平均 masked MAE、平均 masked RMSE、平均 R² 等离线指标，并以 model_metrics 字段返回前端。这样做的意义在于把“模型在测试集上的总体表现”和“当前场景的一次预测结果”区分开来，避免页面指标与离线评估指标混用。",
            "当前版本进一步补充了接口持久化能力。/api/predict 在成功返回结果后，会将请求摘要、模型标识、场景参数和响应摘要写入 prediction_record 表，并向前端返回 prediction_record_id；若持久化过程发生异常，系统会将告警写入 service_log，但不会中断主预测链路。由此，预测接口已经从单纯的结果返回接口升级为可追溯、可审计的工程化接口。",
        ],
    )

    replace_section(
        doc,
        "5.3 在线推理引擎实现",
        [
            "在线推理引擎由 persistent_inference.py 实现，其核心目标是把 AGCRN 模型、标准化器、测试集缓存和节点关系信息在服务启动后一次性加载到内存中，避免每次请求都重新读取权重和数据。引擎初始化阶段会加载数据缓存文件、节点数量、图结构、标准化器以及时间槽信息，并根据邻接矩阵计算节点敏感度 node_sensitivity，为后续情景推演提供节点级扰动依据。",
            "当请求到来时，引擎首先根据 sample_offset 选择测试集样本，再依据场景参数和交通上下文构造 scenario_profile，随后通过 _build_online_window 将原始输入窗口转换为在线场景窗口。模型推理结束后，系统进一步组织历史输入序列、未来真实参考序列、KPI 快照、热点节点列表和空间热力图等结果。由于上述流程全部复用同一个常驻模型实例，因此稳态预测请求可以保持较低延迟。",
            "为了降低模型与服务层的耦合度，当前实现还通过 ENGINE_MANAGER 统一管理常驻引擎实例，并把模型加载、推理调用和缓存管理收口到推理层内部。对相同场景参数和相同样本偏移的重复请求，系统会直接命中缓存并返回 cache_hit=true；若后续需要接入其他预测模型，也可以沿用相同的请求入口和结果组织方式扩展引擎实现，从而为多模型热插拔留下接口抽象基础。",
        ],
    )

    set_paragraph_text(
        doc.paragraphs[340],
        "这种界面组织方式并不是一开始就确定的，而是在多轮调整后逐步收敛而来。早期版本中曾尝试加入更多热点摘要、复杂说明卡片和大面积热力图，但实际预览后发现这会分散注意力。最终版本保留了最能体现主线的信息：预测对象、评估指标、流量曲线和建议输出。对于毕业设计答辩而言，这样的结构更便于老师快速抓住系统重点。图5. 2展示的是系统整体主界面，它能够反映出页面当前采用的“左侧控制与建议、右侧结果展示”的总体组织方式。",
    )
    set_paragraph_text(
        doc.paragraphs[343],
        "为了补充说明左侧决策区域的实现效果，本文进一步给出智能建议区域的局部截图。该区域包括建议生成按钮、AI 引擎状态、最新建议内容以及历史记录滚动区。由于系统后期将 AI 建议改为手动触发，因此这里既能体现功能设计，也能体现页面为了稳定性所做的取舍。当前截图中已经展示了真实建议摘要、优化系数变化范围和历史记录条目，智能决策与历史记录区域的实际界面效果如图5. 3所示。",
    )
    insert_picture_after(doc.paragraphs[340], MAIN_UI_IMAGE, width=Inches(5.8))

    replace_section(
        doc,
        "6.1 测试方法与测试环境",
        [
            "系统测试围绕模型有效性、功能正确性、工程可运行性和回归可验证性四个层面展开。模型有效性测试关注 AGCRN 在 PEMSD4 上的离线评估指标与超参数可复现性；功能正确性测试关注预测接口、场景推演、智能决策、可视化展示和容灾逻辑是否满足预期；工程可运行性测试关注接口响应时间、并发请求表现、缓存命中效果和重复启动稳定性；回归可验证性测试则关注核心工具函数与接口行为能否通过自动化用例稳定复核。",
            "测试环境为本地 Windows 11 开发环境，后端依赖 Python 3.10.11、PyTorch 2.6.0、FastAPI 0.135.1 与 Uvicorn 0.42.0，前端依赖 Node.js、React 18.3.1、Vite 6.0.5 与 TypeScript 5.7.2。模型评估权重使用 my_traffic_system/weights/agcrn_pemsd4_latest.m，对应配置快照为 agcrn_pemsd4_latest.json。性能测试通过 FastAPI TestClient 在本地对 /api/predict 和 /api/llm_decision 进行重复调用，分别统计冷启动、非缓存请求、缓存命中请求和 5 并发请求的响应时间。",
            "为了补充测试体系的规范性，当前版本还加入了基于 unittest 与 FastAPI TestClient 的 7 项自动化用例，测试文件分别为 test/test_my_traffic_system_utils.py 和 test/test_my_traffic_system_api.py。自动化测试覆盖了字段校验、缓存命中、接口返回结构、数据库 schema 与智能决策返回值等关键点，运行结果为 7 项全部通过。这样一来，论文中的测试说明不再仅依赖人工演示，而具备了基础的单元测试与接口集成测试支撑。",
            "为了保证结果可解释，本文明确区分离线评估指标与在线业务指标。前者来源于 evaluate_cache 中的测试集 CSV，用于说明模型总体预测能力；后者来源于单次预测结果组织出的 kpi_snapshot，用于说明当前场景下的业务含义。该区分有助于避免“把某次场景预测值误写成模型总体精度”的问题。",
        ],
    )

    replace_section(
        doc,
        "6.2.2 交通流量预测功能测试",
        [
            "交通流量预测功能测试采用默认权重、默认节点与默认样本偏移进行验证。测试输入为固定的权重路径、PEMSD4 数据集名称、12 步预测长度以及一组可解释的交通上下文参数；预期结果是接口返回 prediction_timestamps、predictions、actual_series、historical_input_series、kpi_snapshot 和 spatial_heatmap 等完整字段，且前端能够依据这些字段正确刷新曲线图和指标卡片。",
            "实际测试结果表明，/api/predict 接口能够稳定返回未来 12 个时间步的流量预测序列，同时给出对应的历史输入、真实参考、KPI 快照、热点节点信息以及 prediction_record_id。为提升测试规范性，本文将该部分核心验证统一归纳为 TC-01 与 TC-02 两类用例：TC-01 关注稳定权重与评估指标能否正确加载，TC-02 关注预测接口字段是否完整、前端图表是否正确刷新。测试结果均符合预期，说明主任务定义已在实现层得到落实。",
        ],
    )

    replace_section(
        doc,
        "6.2.3 参数调节与情景推演测试",
        [
            "情景推演测试的目标不是验证模型是否重新训练，而是验证在线场景构造逻辑是否按照论文定义工作。典型测试用例为：保持样本偏移不变，仅提高 rainfall_mm、large_event_density 与 congestion_index，并检查 scenario_profile 中的 pressure_score 是否同步变化，预测曲线和 KPI 是否发生对应变化。预期结果是同一测试样本在不同场景画像下输出不同的相对趋势，而不是简单返回相同结果。",
            "量化测试表明，在保持其他参数不变的条件下，当 congestion_index 从 3.0 提高到 6.0、再提高到 9.0 时，pressure_score 由 0.264821 升至 0.336821 和 0.408821；对应预测 veh_per_hour 由 1350.175 升至 1393.555 和 1437.360，而 avg_speed_kmh 由 23.462 下降到 23.143 和 22.823。该结果说明系统对拥堵强度的场景构造符合“压力升高、流量累积、速度下降”的基本交通常识。",
            "在降雨扰动测试中，当 rainfall_mm 从 0.0 提高到 30.0 和 60.0 时，pressure_score 由 0.325621 升至 0.367621 和 0.409621；对应 veh_per_hour 由 1404.482 降至 1363.808 和 1323.973，avg_speed_kmh 由 23.192 降至 23.006 和 22.820。由于这些结果来自“场景驱动的输入构造 + 固定模型推理”，而不是重新训练后的模型泛化，因此本文仍将其界定为在线场景推演测试，以保持论文表述与系统能力一致。",
        ],
    )

    replace_section(
        doc,
        "6.2.4 智能决策功能测试",
        [
            "智能决策功能测试分为在线提供方可用和本地容灾回退两类场景。在线模式下，用户手动点击“生成 AI 建议”按钮，接口根据拥堵指标与预测序列返回策略文本、优化系数与结构化说明，前端随后绘制绿色策略推演曲线；预期结果是建议文本、状态标识、历史记录和 decision_record_id 能够正常展示。",
            "定量验证结果表明，在测试序列 [220, 228, 235, 240, 245, 248] 上，接口返回的 optimized_adjustments 为 [0.98, 0.972, 0.964, 0.956, 0.948, 0.94]，对应优化后曲线平均值由 236.000 降至 226.429，平均降幅约为 4.055%。这说明智能决策模块不仅能够“生成建议”，还能够把建议系数稳定映射为可视化策略推演曲线，具备基本的内部一致性和可解释性。",
            "容灾模式测试通过启用本地 mock 或故意制造无效外部配置触发。测试结果表明，当真实大模型接口不可用时，系统不会清空既有预测结果，而是返回本地生成的回退建议，并在前端明确显示容灾状态。这说明智能决策模块已经满足“辅助链路失败不拖垮主预测链路”的基本要求；但其输出仍应理解为辅助分析结果，而非真实交通管控实施后的最终效果。",
        ],
    )

    replace_section(
        doc,
        "6.2.6 稳定性与容错测试",
        [
            "稳定性与容错测试关注重复启动、缓存命中、并发请求、自动化回归和外部依赖异常五类场景。重复启动测试要求前后端服务多次拉起后仍能正常访问；缓存命中测试要求对完全相同的预测请求返回 cache_hit=true；并发测试采用 5 个并发工作线程发送 10 次预测请求；自动化回归测试要求 7 项 unittest 用例全部通过；外部依赖异常测试要求 AI 接口失败时回退到本地 mock 结果。",
            "本地性能测试结果显示：系统冷启动后首次预测请求耗时约 8195.856 ms，主要成本来自常驻推理引擎初始化；在模型已加载的稳态条件下，非缓存预测请求平均响应时间约为 112.010 ms，P95 约为 120.507 ms；缓存命中请求平均响应时间约为 21.959 ms，P95 约为 24.905 ms；5 并发条件下预测请求平均响应时间约为 415.603 ms，P95 约为 512.582 ms。上述结果满足前文提出的非功能需求阈值。",
            "自动化测试方面，test/test_my_traffic_system_utils.py 与 test/test_my_traffic_system_api.py 共执行 7 项断言，涵盖字段校验、缓存命中、接口返回结构、数据库 schema 和智能决策返回值等关键点，结果为全部通过。结合多次重启测试、AI 回退测试、缓存测试和持久化记录测试，可以认为系统已经具备较好的本地演示稳定性和基础回归验证能力。",
        ],
    )

    replace_section(
        doc,
        "6.3 测试结果分析",
        [
            "从模型结果看，AGCRN 在平均指标上优于基础 GRU 基线，尤其在平均 masked RMSE 和平均 R² 上表现更稳定，这说明引入自适应图结构确实增强了模型对路网空间关联的利用能力。但同时，AGCRN 在末步指标上仍存在误差累积，这意味着模型在长时距预测上的稳定性仍有提升空间。因此，本文对模型效果的判断保持在“当前任务设置下具有较好平均性能”的范围内，而不作过度推广。",
            "从系统工程性看，常驻推理引擎、响应缓存、SQLite 持久化和接口分层设计共同改善了在线服务体验。冷启动虽然需要约 8.2 s 完成模型加载，但启动完成后非缓存预测平均响应时间维持在 112 ms 左右，缓存命中请求约为 22 ms，5 并发条件下平均响应时间约为 416 ms，说明系统已经具备软件工程毕业设计所要求的基本可运行性与可展示性。",
            "从测试完整性看，本次修订进一步补齐了三个薄弱环节：第一，功能测试不再只给出“通过/不通过”，而是通过 TC-01 至 TC-08 的方式明确区分了输入条件、预期结果和实际结果；第二，情景推演与智能决策均增加了定量一致性验证，不再停留在“曲线发生变化”的描述层面；第三，自动化测试为关键工具函数与接口行为提供了基础回归支撑。与此同时，论文仍明确区分了“内部逻辑一致性验证”和“真实世界外场验证”的边界，从而避免对系统能力作超出事实的推断。",
        ],
    )

    replace_section(
        doc,
        "7.1 总结",
        [
            "本文围绕城市交通流量预测这一主任务，完成了一套基于 PEMSD4 与 AGCRN 的系统设计与实现。与只停留在离线模型训练的实现方式不同，本文把模型训练、权重导出、常驻推理、接口服务、前端可视化和智能决策组织为统一链路，使交通流量预测能力能够以可交互系统形式被调用和展示。",
            "在模型层面，本文给出了可复现实验设置，并明确说明了 AGCRN 的输入输出维度、核心超参数以及与在线场景推演模块之间的真实关系。测试结果表明，AGCRN 在 PEMSD4 上取得了较好的平均预测指标，并在平均误差与平均拟合度上优于基础 GRU 基线。与此同时，论文也客观指出了模型在长时距预测上的误差累积问题，避免对模型能力作超出事实的扩展性表述。",
            "在系统层面，本文通过 FastAPI、React 与常驻推理引擎构建了可稳定运行的交通流量预测系统，并进一步补充了 SQLite 持久化设计、容器化部署方案、规范化测试用例和自动化回归测试。需要如实说明的是，当前实现仍属于面向大规模时空交通数据场景的单节点演示版本，而不是已经完成的分布式生产系统；但其接口设计、数据结构和部署路径已经为后续扩展提供了较清晰的工程基础。总体而言，本文完成的是一个围绕交通流量预测主线、兼顾模型理解、系统实现与论文规范性的本科毕业设计系统。",
        ],
    )

    set_paragraph_text(
        doc.paragraphs[389],
        "模型层面也可以继续比较其他适合交通流量预测的结构，并进一步引入 AdpSTGCN 这类自适应多视图图卷积模型[20]、MoGERNN 这类面向未观测点位的归纳式预测模型[23]，以及面向更广义时空图预测任务的最新综述成果[24]进行扩展。对于毕业设计阶段而言，本文选择保持主线聚焦，没有继续扩展多个模型并存，但这并不妨碍后续在研究层面继续深入。",
    )

    references = [
        "Chen H, Huang J, Lu Y, et al. Multi-scale spatio-temporal graph neural network for urban traffic flow prediction[J]. Scientific Reports, 2025, 15:26732. DOI:10.1038/s41598-025-11072-0.",
        "Jin G, Liang Y, Fang Y, et al. Spatio-Temporal Graph Neural Networks for Predictive Learning in Urban Computing: A Survey[J]. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(10):5388-5408. DOI:10.1109/TKDE.2023.3333824.",
        "Zheng Y, Capra L, Wolfson O, et al. Urban Computing: Concepts, Methodologies, and Applications[J]. ACM Transactions on Intelligent Systems and Technology, 2014, 5(3):1-55. DOI:10.1145/2629592.",
        "Feng J, Du C, Mu Q. Traffic Flow Prediction Based on Federated Learning and Spatio-Temporal Graph Neural Networks[J]. ISPRS International Journal of Geo-Information, 2024, 13(6):210. DOI:10.3390/ijgi13060210.",
        "Y. Lv, Y. Duan, W. Kang, Z. Li and F.-Y. Wang. Traffic Flow Prediction With Big Data: A Deep Learning Approach[J]. IEEE Transactions on Intelligent Transportation Systems, 2015, 16(2):865-873. DOI:10.1109/TITS.2014.2345663.",
        "Tedjopurnomo D A, Bao Z, Zheng B, et al. A Survey on Modern Deep Neural Network for Traffic Prediction: Trends, Methods and Challenges[J]. IEEE Transactions on Knowledge and Data Engineering, 2022, 34(4):1544-1561. DOI:10.1109/TKDE.2020.3001195.",
        "Zheng Y, Liu Y, Yuan J, et al. Urban Computing with Taxicabs[C]//Proceedings of the 13th ACM International Conference on Ubiquitous Computing. New York: ACM, 2011:89-98. DOI:10.1145/2030112.2030126.",
        "Li Y, Yu R, Shahabi C, et al. Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting[EB/OL]. 2017-07-06. https://arxiv.org/abs/1707.01926. DOI:10.48550/arXiv.1707.01926.",
        "刘明宇,吴建平,王钰博,等.基于深度学习的交通流量预测[J].系统仿真学报,2018,30(11):4129-4136+4144. DOI:10.16182/j.issn1004731x.joss.201811007.",
        "肖建力,邱雪,张扬,等.交通大模型综述[J].交通运输工程学报,2025(1).",
        "郭德.城市短期交通流量预测[D].济南：山东大学,2018.",
        "田楚杰.神经网络在时间序列与时空序列流量预测中的应用与研究[D].北京：北京邮电大学,2021.",
        "Williams B M, Hoel L A. Modeling and Forecasting Vehicular Traffic Flow as a Seasonal ARIMA Process: Theoretical Basis and Empirical Results[J]. Journal of Transportation Engineering, 2003, 129(6):664-672. DOI:10.1061/(ASCE)0733-947X(2003)129:6(664).",
        "Wang J, Ji J, Jiang Z, et al. Traffic Flow Prediction Based on Spatiotemporal Potential Energy Fields[J]. IEEE Transactions on Knowledge and Data Engineering, 2023, 35:9073-9087.",
        "张佳宁.基于神经网络的城市交通流量预测模型研究[D].广州：广东工业大学,2016. DOI:10.7666/d.Y3041620.",
        "罗向龙,焦琴琴,牛力瑶,等.基于深度学习的短时交通流预测[J].计算机应用研究,2017,34(1):4. DOI:10.3969/j.issn.1001-3695.2017.01.018.",
        "Feng X, Sheng L, Zhu L, et al. Traffic Flow Prediction in Complex Transportation Networks via a Spatiotemporal Causal-Trend Network[J]. Mathematics, 2026, 14(3):443. DOI:10.3390/math14030443.",
        "Zheng C, Fan X, Pan S, et al. Spatio-Temporal Joint Graph Convolutional Networks for Traffic Forecasting[J]. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(1):372-385. DOI:10.1109/TKDE.2023.3284156.",
        "YU B, YIN H, ZHU Z. Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting[C]//Proceedings of the Twenty-Seventh International Joint Conference on Artificial Intelligence. Stockholm: IJCAI, 2018:3634-3640.",
        "Zhang X, Chen X, Tang H, et al. AdpSTGCN: Adaptive Spatial-Temporal Graph Convolutional Network for Traffic Forecasting[J]. Knowledge-Based Systems, 2024, 301:112295. DOI:10.1016/j.knosys.2024.112295.",
        "BAI L, YAO L, LI C, et al. Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting[C]//Advances in Neural Information Processing Systems. Red Hook: Curran Associates, 2020:17804-17815.",
        "CHEN C, PETTY K, SKABARDONIS A, et al. Freeway Performance Measurement System: Mining Loop Detector Data[J]. Transportation Research Record: Journal of the Transportation Research Board, 2001, 1748(1):96-102.",
        "Zhou Q, Zhang Y, Makridis M A, et al. MoGERNN: An Inductive Traffic Predictor for Unobserved Locations[J]. Transportation Research Part C: Emerging Technologies, 2025, 174:105080. DOI:10.1016/j.trc.2025.105080.",
        "Capone V, Casolaro A, Camastra F. Spatio-temporal Prediction Using Graph Neural Networks: A Survey[J]. Neurocomputing, 2025, 643:130400. DOI:10.1016/j.neucom.2025.130400.",
    ]
    replace_reference_block(doc, references)

    update_table_rows(
        doc.tables[3],
        [
            ["用例ID/测试模块", "输入条件与预期结果", "实际结果"],
            ["TC-01 模型训练与评估", "加载稳定权重与配置快照；预期能够复现实验指标并完成 AGCRN/GRU 对比", "通过；AGCRN 平均 RMSE 34.279，优于 GRU 的 36.166"],
            ["TC-02 交通流量预测", "提交 12 步 /api/predict 请求；预期返回曲线、KPI、热力图与记录 ID", "通过；字段完整，前端图表可正常刷新"],
            ["TC-03 情景推演", "提高 congestion_index 或 rainfall_mm；预期 pressure_score 与 KPI 同步变化", "通过；拥堵 3→9 时 pressure_score 0.264821→0.408821"],
            ["TC-04 智能决策", "触发 /api/llm_decision；预期返回建议文本、优化系数与历史记录 ID", "通过；优化后曲线平均降幅约 4.055%"],
            ["TC-05 容灾机制", "禁用真实提供方或启用 mock；预期 AI 失败不影响预测链路", "通过；fallback 状态可识别且预测接口保持可用"],
            ["TC-06 缓存命中", "连续发送相同预测请求；预期 cache_hit=true 且响应时间明显下降", "通过；平均 21.959 ms，P95 24.905 ms"],
            ["TC-07 并发性能", "5 线程发送 10 次预测请求；预期平均响应时间低于 500 ms", "通过；平均 415.603 ms，P95 512.582 ms"],
            ["TC-08 自动化回归", "运行 unittest + TestClient 用例；预期关键工具函数与接口断言全部通过", "通过；7/7 项用例通过"],
        ],
    )

    replace_media_image(doc, "/word/media/image8.png", DECISION_IMAGE)
    doc.save(OUTPUT_DOCX)


if __name__ == "__main__":
    main()
