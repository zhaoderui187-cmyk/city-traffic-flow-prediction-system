from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from docx.table import Table
from docx.text.paragraph import Paragraph


SOURCE_DOCX = Path(r"C:\Users\27336\Desktop\毕设\初稿\初稿6_盲审修改版.docx")
OUTPUT_DOCX = Path(r"C:\Users\27336\Desktop\毕设\初稿\初稿7_终稿增强版.docx")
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


def find_paragraph_index(doc: Document, predicate) -> int:
    for index, paragraph in enumerate(doc.paragraphs):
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


def replace_range(doc: Document, start_predicate, end_predicate, new_paragraphs: list[str]) -> None:
    start_index = find_paragraph_index(doc, start_predicate)
    end_index = find_paragraph_index(doc, end_predicate)
    if end_index <= start_index:
        raise ValueError("End paragraph must be after start paragraph.")

    start_paragraph = doc.paragraphs[start_index]
    body_style = start_paragraph.style

    set_paragraph_text(start_paragraph, new_paragraphs[0])
    for paragraph in list(doc.paragraphs[start_index + 1 : end_index]):
        remove_paragraph(paragraph)

    anchor = start_paragraph
    for text in new_paragraphs[1:]:
        anchor = insert_paragraph_after(anchor, text, body_style)


def replace_paragraph(doc: Document, predicate, new_text: str) -> Paragraph:
    paragraph = doc.paragraphs[find_paragraph_index(doc, predicate)]
    set_paragraph_text(paragraph, new_text)
    return paragraph


def insert_after_match(doc: Document, predicate, text: str) -> Paragraph:
    paragraph = doc.paragraphs[find_paragraph_index(doc, predicate)]
    return insert_paragraph_after(paragraph, text, paragraph.style)


def ensure_table_columns(table: Table, total_columns: int) -> None:
    while len(table.columns) < total_columns:
        table.add_column(Inches(1.0))


def update_table_rows(table: Table, rows: list[list[str]]) -> None:
    while len(table.rows) < len(rows):
        table.add_row()
    for row_index, values in enumerate(rows):
        for col_index, value in enumerate(values):
            table.cell(row_index, col_index).text = value


def replace_media_image(doc: Document, media_name: str, image_path: Path) -> None:
    if not image_path.exists():
        return
    for part in doc.part.related_parts.values():
        if str(getattr(part, "partname", "")) == media_name:
            part._blob = image_path.read_bytes()
            return


def main() -> None:
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(f"Source thesis file not found: {SOURCE_DOCX}")

    shutil.copy2(SOURCE_DOCX, OUTPUT_DOCX)
    doc = Document(OUTPUT_DOCX)

    replace_paragraph(
        doc,
        lambda p: p.text.strip().startswith("从数据条件来看，随着传感器布设"),
        "从数据条件来看，随着传感器布设、浮动车轨迹采集和路网监测平台逐步完善，城市交通系统已经能够持续积累较为密集的时空数据[3][7][22]。道路节点的流量、速度、占有率等信息会以分钟级甚至更短间隔被记录下来。这说明交通分析工作已经不再缺少原始数据，真正的难点转向了如何把这些数据组织起来、如何提取其中的时空关联、如何把预测结果用系统化方式呈现给使用者。",
    )

    replace_section(
        doc,
        "1.2.2 深度学习与时空预测模型",
        [
            "近年的交通预测研究已经从“单一模型罗列”逐渐转向对时空图神经网络谱系的系统梳理。相关综述工作从城市计算、交通预测和深度学习方法三个维度总结了统计模型、循环神经网络、图卷积网络与复合时空结构的发展脉络[2][6][10]。这一变化说明，当前研究重点已不再只是证明“深度学习优于传统方法”，而是进一步比较不同结构在空间关系表达、长时距预测、部署复杂度和可扩展性上的差异。",
            "在深度学习方法中，LSTM、GRU 等循环神经网络较早被引入交通流量预测任务[5][9][16]。这类方法能够较好地学习时间维度上的非线性依赖关系，相比传统统计模型更适合处理波动较大的交通序列。但其不足也很明显：它们往往把每个监测点视为相互独立的时间序列，难以显式描述节点之间的空间传播关系。当路网中存在显著的上下游联动和区域扩散效应时，仅依赖时间递归结构通常不足以完整刻画真实交通状态。",
            "为弥补这一不足，研究者进一步提出了多类时空图模型。DCRNN[8]通过扩散卷积建模有向路网中的传播过程；GMAN[15]和 STJGCN[18]强调跨时间步与跨节点的联合关系建模；STGCN[19]结构规则、训练效率较高，但对预定义邻接矩阵依赖相对更强；AGCRN[21]则通过可学习节点嵌入构造自适应图结构，在不完全依赖人工固定邻接矩阵的前提下学习节点关联强度。2024 年以来，研究还进一步扩展到联邦学习驱动的分布式交通预测[4]、多视图自适应时空图卷积[20]、面向未观测节点的归纳式预测[23]以及因果趋势建模框架[17]，说明交通流量预测正在向隐式关系学习、部署弹性和外部约束建模三个方向持续演进。",
            "从本文选型需求看，论文不仅要求模型在测试集上取得稳定指标，还要求模型能够被封装为常驻服务，并与场景推演、接口服务和前端展示形成统一链路。与基础 GRU 相比，AGCRN 可以显式利用路网空间关系；与过度依赖固定图结构的方案相比，AGCRN 在配置复杂度、部署成本和空间表达能力之间取得了更适合本科毕业设计的平衡。因此，本文最终选用 AGCRN 作为核心预测模型，并在实验部分使用 GRU 作为基础深度学习基线，以验证引入自适应图结构后的性能收益。",
        ],
    )

    replace_section(
        doc,
        "4.2.1 数据设计概述",
        [
            "系统数据设计可分为四个层次：第一层是原始交通数据层，主要包括 PEMSD4 的 .geo、.rel 与 .dyna 文件，用于描述节点信息、路网关系和时序流量；第二层是训练与评估缓存层，包括标准化后的 npz 缓存文件、训练导出的权重文件和评估 CSV；第三层是在线推理数据层，负责组织请求参数、场景画像、预测结果、KPI 快照和热力图载荷；第四层是业务持久化层，用于记录预测历史、决策建议和服务日志。",
            "与上一版仅给出逻辑表设计不同，当前修订稿进一步补充了物理数据库设计。答辩演示版采用轻量级 SQLite 作为落地数据库，数据库文件位于 my_traffic_system/runtime_cache/traffic_system.db，优点是零额外服务依赖、便于本地部署和快速备份。数据库初始化脚本同步保存在 my_traffic_system/deploy/traffic_system_schema.sql 中，保证论文中的表结构说明与代码实现一致。",
            "其中，prediction_record 表用于记录预测历史，字段包括 record_id TEXT PRIMARY KEY、created_at TEXT、model_name TEXT、dataset_name TEXT、sample_offset INTEGER、horizon_steps INTEGER、cache_hit INTEGER、request_payload TEXT 和 response_summary TEXT，并建立 idx_prediction_model_time 索引以支持按模型、数据集与时间倒序查询；decision_record 表用于记录智能决策结果，字段包括 record_id TEXT PRIMARY KEY、created_at TEXT、llm_provider TEXT、llm_model TEXT、is_fallback INTEGER、request_payload TEXT、strategy_text TEXT、optimized_adjustments TEXT 和 response_summary TEXT，并建立 idx_decision_provider_time 索引；service_log 表则采用自增主键 id INTEGER PRIMARY KEY AUTOINCREMENT，记录 event_type、level 和 detail，用于异常排查与运行审计。",
            "在当前单机演示版本中，SQLite 已能够满足预测记录、建议记录和服务日志的持久化需求；若后续扩展到多节点并发部署，只需保持字段定义不变并迁移到 PostgreSQL、MySQL 等关系数据库即可。这样既保证了当前实现的落地性，也保留了后续扩展时的数据结构稳定性。",
        ],
    )

    replace_section(
        doc,
        "4.2.4 接口数据结构设计",
        [
            "接口数据结构设计直接决定前后端联调效率和持久化记录的一致性。预测接口 PredictRequest 的核心字段包括：model_name（字符串，当前固定为 AGCRN）、weights_path（字符串，权重文件路径）、config_json_path（可选字符串，配置快照路径）、generator_params（对象，包含 rainfall_mm: float、large_event_density: float、holiday_factor: float 等场景参数）、traffic_context（对象，包含 congestion_index: float、avg_speed_kmh: float、queue_length: int、intersection_saturation: float、incident_count: int、peak_period: string 等上下文参数）、dataset_name（字符串，默认值为 PEMSD4）、sample_offset（整数，要求非负）、horizon_steps（可选整数）以及 single_step（布尔值）。",
            "预测接口返回体包含 prediction_timestamps、input_window_timestamps、predictions、actual_series、historical_input_series、kpi_snapshot、spatial_heatmap、hotspot_labels、scenario_profile 和 model_metrics 等字段。为了增强可追溯性，当前实现还新增了 prediction_record_id（字符串）作为预测记录主键，前端若需要历史回放或实验记录导出，可以直接据此关联持久化结果。",
            "智能决策接口 LLMDecisionRequest 的输入结构更聚焦于业务解释层，主要包括 congestion_metrics（对象）、predicted_series（数组）、horizon_steps（整数）和 include_prompt_preview（布尔值）。其输出不仅包括 strategy_text、structured_strategy、optimized_adjustments、optimized_curve、is_fallback 和 fallback_reason，还新增了 decision_record_id（字符串），用于把建议文本、优化系数和回退状态与数据库记录一一对应。",
            "上述接口设计保证了“请求字段约束、响应字段展示、持久化字段落盘”三者使用同一套数据口径。与只在论文中列举概念字段不同，当前字段集合已经在 FastAPI 的 Pydantic 模型、SQLite 表结构和前端类型定义中形成统一约束，因此更符合软件工程中接口设计可实现、可验证、可维护的要求。",
        ],
    )

    replace_section(
        doc,
        "4.4 系统运行与部署设计",
        [
            "当前系统仍以单机部署模式作为答辩演示与本地测试的主方案。部署链路可以概括为：浏览器访问前端页面，前端通过 HTTP 调用 FastAPI 服务，FastAPI 再通过常驻推理引擎调用固定权重 AGCRN 模型完成预测；当用户主动请求智能建议时，后端再按需调用外部大模型接口或本地 mock 容灾逻辑。该模式的优点是部署简单、调试方便、便于在答辩现场稳定演示。",
            "与上一版仅停留在概念性描述不同，当前版本已经补充了可执行的容器化部署方案。后端镜像构建文件位于 my_traffic_system/deploy/Dockerfile.api，负责安装 Python 依赖并启动 Uvicorn；前端镜像构建文件位于 my_traffic_system/deploy/Dockerfile.frontend，负责完成 React 静态资源构建并交由 Nginx 托管；docker-compose.yml 将两者组织为 traffic-api 与 traffic-frontend 两个服务；nginx.conf 则负责把 /api/ 请求反向代理到 traffic-api:8000。与此同时，docker-compose 还将 runtime_cache 和 weights 目录以卷挂载方式映射到容器内，以保证模型权重与运行记录不会因容器重建而丢失。",
            "从“基于大数据”的题目定位出发，本文将当前实现明确界定为面向大规模时空交通数据场景的单节点演示版本，而不是已经完成的分布式生产系统。若继续向高并发场景扩展，可在现有容器化方案基础上进一步拆分为前端网关层、预测服务层、决策服务层和关系数据库层，并通过 Nginx 负载均衡、消息队列和独立数据库实例提升吞吐能力。也就是说，当前论文既如实交代了现有实现边界，也给出了从单机演示版演进到多服务部署版的明确技术路径。",
        ],
    )

    replace_section(
        doc,
        "5.2 后端预测接口实现",
        [
            "后端核心文件为 my_traffic_system/api_server.py。该文件通过 FastAPI 定义预测接口与智能决策接口，并负责组织配置快照、模型指标、场景参数和推理结果。预测请求首先由 PredictRequest 模型完成字段校验与默认值填充，避免前端直接把不完整或类型不一致的参数送入推理层。与此同时，后端通过 _load_optional_config_json 和 _flatten_config 两个步骤将权重快照中的模型配置与运行时覆盖参数合并，保证训练阶段与在线阶段使用的关键超参数保持一致。",
            "在返回结果组织上，后端不仅输出预测序列，还同步读取 evaluate_cache 中的评估 CSV，自动整理平均 masked MAE、平均 masked RMSE、平均 R² 等离线指标，并以 model_metrics 字段返回前端。这样做的意义在于把“模型在测试集上的总体表现”和“当前场景的一次预测结果”区分开来，避免页面指标与离线评估指标混用。",
            "这一版本进一步补充了接口落盘能力。/api/predict 在成功返回预测结果后，会调用 persistence.py 中的 record_prediction 将请求摘要、场景参数、模型标识和响应摘要写入 prediction_record 表，并把 prediction_record_id 一并返回前端；若持久化失败，系统会把警告写入 service_log，但不会中断主预测链路。由此，预测接口已从“只负责返回结果”的展示型接口，升级为“可追溯、可审计、可复盘”的工程化接口。",
        ],
    )

    replace_section(
        doc,
        "5.3 在线推理引擎实现",
        [
            "在线推理引擎由 persistent_inference.py 实现，其核心目标是把 AGCRN 模型、标准化器、测试集缓存和节点关系信息在服务启动后一次性加载到内存中，避免每次请求都重新读取权重和数据。引擎初始化阶段会加载数据缓存文件、节点数量、图结构、标准化器以及时间槽信息，并根据邻接矩阵计算节点敏感度 node_sensitivity，为后续情景推演提供节点级扰动依据。",
            "当请求到来时，引擎首先根据 sample_offset 选择测试集样本，再依据场景参数和交通上下文构造 scenario_profile，随后通过 _build_online_window 将原始输入窗口转换为在线场景窗口。模型推理结束后，系统进一步组织历史输入序列、未来真实参考序列、KPI 快照、热点节点列表和空间热力图等结果。由于上述流程全部复用同一个常驻模型实例，因此稳态预测请求可以保持较低延迟。",
            "为了提高重复请求场景下的效率，引擎内部维护了一个基于请求签名的响应缓存。对相同场景参数和相同样本偏移的重复请求，系统会直接命中缓存并返回 cache_hit=true。与此同时，ENGINE_MANAGER 负责统一管理常驻引擎实例，使接口层不需要直接操作模型细节，从而把“请求组织”和“模型推理”这两类职责清晰拆开。虽然当前系统尚未实现完全意义上的多模型热插拔，但通过这种管理方式，后续接入其他预测模型时只需新增对应引擎与配置，而不必重写整套接口逻辑。",
        ],
    )

    replace_section(
        doc,
        "5.5 智能决策功能实现",
        [
            "智能决策接口定义在 api_server.py 的 /api/llm_decision 中。该接口接收当前拥堵指标、预测序列、热点节点信息和时间范围等上下文，随后组织为结构化提示词，要求大模型从交通疏导角度输出策略说明、风险关注点和优化系数。需要强调的是，该接口的职责是解释和辅助比较，而不是替代 AGCRN 完成数值预测；主预测曲线始终由 AGCRN 输出，建议文本与优化系数只是附加决策层信息。",
            "系统对大模型调用设置了两类保护措施。第一，API 密钥通过本地配置文件或环境变量读取，日志中只保留脱敏后的片段；第二，一旦外部接口超时、返回异常或未配置可用提供方，系统会自动切换到本地 mock 建议模式，并在返回结果中明确标识 fallback_reason。这样可以保证“AI 出错不影响主预测链路”的设计目标。",
            "与上一版相比，当前接口还会在返回前调用 record_decision，将 llm_provider、llm_model、is_fallback、strategy_text、optimized_adjustments 和 response_summary 写入 decision_record 表，并向前端返回 decision_record_id。这样一来，前端历史记录区展示的内容已不再只是内存态临时结果，而是能够与持久化记录建立对应关系。前端展示的绿色优化曲线本质上是基于大模型返回的优化系数对预测序列进行后处理后的策略推演结果，用于帮助用户比较“原始预测”和“建议后趋势”之间的差异；它并不等同于真实交通控制措施实施后的实测流量，因此论文在这里必须避免将其表述为经过现场验证的真实改善效果。",
        ],
    )

    replace_paragraph(
        doc,
        lambda p: "图5. 4展示的是系统整体主界面" in p.text,
        "这种界面组织方式并不是一开始就确定的，而是在多轮调整后逐步收敛而来。早期版本中曾尝试加入更多热点摘要、复杂说明卡片和大面积热力图，但实际预览后发现这会分散注意力。最终版本保留了最能体现主线的信息：预测对象、评估指标、流量曲线和建议输出。对于毕业设计答辩而言，这样的结构更便于老师快速抓住系统重点。图5. 2展示的是系统整体主界面，它能够反映出页面当前采用的“左侧控制与建议、右侧结果展示”的总体组织方式。",
    )
    replace_paragraph(
        doc,
        lambda p: "为了补充说明左侧决策区域的实现效果" in p.text,
        "为了补充说明左侧决策区域的实现效果，本文进一步给出智能建议区域的局部截图。该区域包括建议生成按钮、AI 引擎状态、最新建议内容以及历史记录滚动区。由于系统后期将 AI 建议改为手动触发，因此这里既能体现功能设计，也能体现页面为了稳定性所做的取舍。智能决策与历史记录区域的实际界面效果如图5. 3所示。",
    )
    insert_picture_after(
        doc.paragraphs[
            find_paragraph_index(
                doc,
                lambda p: p.text.strip().startswith("这种界面组织方式并不是一开始就确定的"),
            )
        ],
        MAIN_UI_IMAGE,
        width=Inches(5.8),
    )
    insert_after_match(
        doc,
        lambda p: p.text.strip() == "图5. 2 系统主界面",
        "从图5. 2可以看出，主界面把模型评估指标、业务 KPI 和预测曲线集中展示在右侧，使答辩展示时的视觉焦点始终围绕“预测是否有效”这一核心问题展开；左侧则保留参数控制与建议生成入口，既保证交互性，又避免让界面信息层级过于分散。",
    )
    insert_after_match(
        doc,
        lambda p: p.text.strip() == "图5. 3 智能决策与历史记录区域",
        "从图5. 3可以看出，智能决策区域已经不再是空白占位，而是能够展示最新一次建议摘要、优化系数变化范围和历史记录条目。该设计一方面满足了“建议可读、可追溯”的要求，另一方面也为后续接入更完整的建议查询或导出功能预留了界面位置。",
    )

    replace_section(
        doc,
        "6.1 测试方法与测试环境",
        [
            "系统测试围绕模型有效性、功能正确性、持久化可追溯性和工程可运行性四个层面展开。模型有效性测试关注 AGCRN 在 PEMSD4 上的离线评估指标与超参数可复现性；功能正确性测试关注预测接口、场景推演、智能决策和可视化展示是否满足预期；持久化测试关注 prediction_record、decision_record 与 service_log 的落盘行为是否正确；工程可运行性测试则关注接口响应时间、并发请求表现、缓存命中效果和重复启动稳定性。",
            "测试环境为本地 Windows 11 开发环境，后端依赖 Python 3.10.11、PyTorch 2.6.0、FastAPI 0.135.1 与 Uvicorn 0.42.0，前端依赖 Node.js、React 18.3.1、Vite 6.0.5 与 TypeScript 5.7.2。模型评估权重使用 my_traffic_system/weights/agcrn_pemsd4_latest.m，对应配置快照为 agcrn_pemsd4_latest.json。性能测试通过 FastAPI TestClient 在本地对 /api/predict 和 /api/llm_decision 进行重复调用，分别统计冷启动、非缓存请求、缓存命中请求和 5 并发请求的响应时间。",
            "为了补齐自动化测试环节，当前版本新增了基于 unittest 与 FastAPI TestClient 的 7 个自动化用例，测试文件分别为 test/test_my_traffic_system_utils.py 和 test/test_my_traffic_system_api.py。前者验证数值解析、指标聚合与数据库 schema，后者验证预测接口、缓存命中和智能决策接口的集成行为。自动化测试结果为 7 项全部通过，说明论文中的主要接口和关键工具函数已经具备基础回归验证能力。",
            "为保证测试结果可解释，本文继续明确区分离线评估指标与在线业务指标：前者来源于 evaluate_cache 中的测试集 CSV，用于说明模型总体预测能力；后者来源于单次预测结果组织出的 kpi_snapshot，用于说明当前场景下的业务含义。该区分有助于避免“把某次场景预测值误写成模型总体精度”的问题。",
        ],
    )

    replace_section(
        doc,
        "6.2.2 交通流量预测功能测试",
        [
            "交通流量预测功能测试采用默认权重、默认节点与默认样本偏移进行验证。测试输入为固定的权重路径、PEMSD4 数据集名称、12 步预测长度以及一组可解释的交通上下文参数；预期结果是接口返回 prediction_timestamps、predictions、actual_series、historical_input_series、kpi_snapshot 和 spatial_heatmap 等完整字段，且前端能够依据这些字段正确刷新曲线图和指标卡片。",
            "实际测试结果表明，/api/predict 接口能够稳定返回未来 12 个时间步的流量预测序列，同时给出对应的历史输入、真实参考、KPI 快照、热点节点信息与 prediction_record_id。前端主图中的纵轴始终以流量为单位，未再出现“系统标题写流量、曲线实际展示速度”的口径不一致问题，说明主任务定义已在实现层得到落实。为提升测试规范性，本文将核心测试项整理为表6- 2中的 TC-01 至 TC-08，用例中明确区分了输入条件、预期输出与实际结果。",
        ],
    )

    replace_section(
        doc,
        "6.2.3 参数调节与情景推演测试",
        [
            "情景推演测试的目标不是验证模型是否重新训练，而是验证在线场景构造逻辑是否按照论文定义工作。典型测试方式为：保持样本偏移不变，分别提高 congestion_index 或 rainfall_mm，检查 scenario_profile 中的 pressure_score 是否同步变化，并观察预测曲线与 KPI 是否呈现可解释的单调趋势。预期结果是同一测试样本在不同场景画像下输出不同的相对趋势，而不是简单返回相同结果。",
            "量化测试结果表明，在保持其他参数不变的条件下，当 congestion_index 从 3.0 提高到 6.0、再提高到 9.0 时，pressure_score 由 0.264821 增至 0.336821 和 0.408821；对应的预测 veh_per_hour 由 1350.175 增至 1393.555 和 1437.360，而 avg_speed_kmh 则由 23.462 下降到 23.143 和 22.823。说明系统对拥堵强度的场景建模符合“压力升高、流量累积、速度下降”的基本交通常识。",
            "在降雨扰动测试中，当 rainfall_mm 从 0.0 提高到 30.0 和 60.0 时，pressure_score 由 0.325621 增至 0.367621 和 0.409621；对应 veh_per_hour 由 1404.482 降至 1363.808 和 1323.973，avg_speed_kmh 由 23.192 降至 23.006 和 22.820。该结果说明当前场景构造逻辑能够把降雨因素映射为更保守的流量与速度预测。需要强调的是，这里验证的是“内部逻辑单调性与一致性”，而不是现场交通规律的最终实证结论，因此本文仍将其界定为在线场景推演测试，而非真实世界因果验证。",
        ],
    )

    replace_section(
        doc,
        "6.2.4 智能决策功能测试",
        [
            "智能决策功能测试分为在线提供方可用和本地容灾回退两类场景。在线模式下，用户手动点击“生成 AI 建议”按钮，接口根据拥堵指标与预测序列返回策略文本、优化系数与结构化说明，前端随后绘制绿色策略推演曲线；预期结果是建议文本、状态标识、历史记录和 decision_record_id 能够正常展示。容灾模式测试则通过启用本地 mock 或故意制造无效外部配置触发，预期系统应返回本地建议而不影响主预测曲线。",
            "定量验证结果表明，在测试序列 [220, 228, 235, 240, 245, 248] 上，接口返回的 optimized_adjustments 为 [0.98, 0.972, 0.964, 0.956, 0.948, 0.94]，对应优化后曲线平均值由 236.000 降至 226.429，平均降幅约为 4.055%。这说明智能决策模块至少满足两点：其一，优化系数能够被稳定解析并映射为可视化曲线；其二，策略推演结果相对于原始预测曲线保持了方向一致、幅度可解释的变化关系。",
            "容灾测试结果表明，当真实大模型接口不可用时，系统不会清空既有预测结果，而是返回本地生成的回退建议，并在前端明确显示容灾状态。需要进一步说明的是，当前量化结果反映的是“建议输出与曲线后处理逻辑是否自洽”，而不是交通疏导措施在真实道路中的最终效果。因此，本文将智能决策模块定位为辅助分析与方案比较工具，而非经过外场验证的交通控制系统。",
        ],
    )

    replace_section(
        doc,
        "6.2.6 稳定性与容错测试",
        [
            "稳定性与容错测试关注重复启动、缓存命中、并发请求、自动化回归和外部依赖异常五类场景。重复启动测试要求前后端服务多次拉起后仍能正常访问；缓存命中测试要求对完全相同的预测请求返回 cache_hit=true；并发测试采用 5 个并发工作线程发送 10 次预测请求；自动化回归测试要求 7 个 unittest 用例全部通过；外部依赖异常测试要求 AI 接口失败时回退到本地 mock 结果。",
            "本地性能测试结果显示：系统冷启动后首次预测请求耗时约 8195.856 ms，主要成本来自常驻推理引擎初始化；在模型已加载的稳态条件下，非缓存预测请求平均响应时间约为 112.010 ms，P95 约为 120.507 ms；缓存命中请求平均响应时间约为 21.959 ms，P95 约为 24.905 ms；5 并发条件下预测请求平均响应时间约为 415.603 ms，P95 约为 512.582 ms。上述结果满足前文提出的非功能需求阈值。",
            "自动化测试方面，test/test_my_traffic_system_utils.py 与 test/test_my_traffic_system_api.py 共执行 7 项断言，涵盖字段校验、缓存命中、接口返回结构、数据库 schema 和智能决策返回值等关键点，结果为全部通过。结合多次重启测试、AI 回退测试、持久化记录测试和缓存测试，可以认为系统已经具备较好的本地演示稳定性和基础回归验证能力。",
        ],
    )

    replace_section(
        doc,
        "6.3 测试结果分析",
        [
            "从模型结果看，AGCRN 在平均指标上优于基础 GRU 基线，尤其在平均 masked RMSE 和平均 R² 上表现更稳定，这说明引入自适应图结构确实增强了模型对路网空间关联的利用能力。但同时，AGCRN 在末步指标上仍存在误差累积，这意味着模型在长时距预测上的稳定性仍有提升空间。因此，本文对模型效果的判断保持在“当前任务设置下具有较好平均性能”的范围内，而不作过度推广。",
            "从系统工程性看，常驻推理引擎、响应缓存、SQLite 持久化和接口分层设计共同提升了在线服务体验。冷启动需要约 8.2 s 完成模型加载，但启动完成后非缓存预测平均响应时间约为 112 ms，缓存命中请求约为 22 ms，5 并发条件下平均响应时间约为 416 ms，说明系统已经具备本科毕业设计所要求的基本可运行性与可展示性。更重要的是，prediction_record 与 decision_record 的引入，使系统从“只展示结果”进一步升级为“可追溯、可复盘”的演示系统。",
            "从测试完整性看，本次修订补齐了三个之前较弱的环节：第一，表6- 2按用例 ID、测试条件、预期结果和实际结果重构了功能测试表达；第二，情景推演与智能决策均增加了定量一致性验证，不再停留在“曲线发生变化”的描述层面；第三，自动化测试新增了 7 项回归用例，为后续继续修改代码提供了基础验证手段。与此同时，论文仍明确区分了“内部逻辑一致性验证”和“真实世界外场验证”的边界，从而避免对系统能力做超出事实的推断。",
        ],
    )

    replace_section(
        doc,
        "7.1 总结",
        [
            "本文围绕城市交通流量预测这一主任务，完成了一套基于 PEMSD4 与 AGCRN 的系统设计与实现。与只停留在离线模型训练的实现方式不同，本文把模型训练、权重导出、常驻推理、接口服务、前端可视化、智能决策和结果持久化组织为统一链路，使交通流量预测能力能够以可交互系统形式被调用、展示和复盘。",
            "在模型层面，本文给出了可复现实验设置，并明确说明了 AGCRN 的输入输出维度、核心超参数以及与在线场景推演模块之间的真实关系。测试结果表明，AGCRN 在 PEMSD4 上取得了较好的平均预测指标，并在平均误差与平均拟合度上优于基础 GRU 基线。与此同时，论文也客观指出了模型在长时距预测上的误差累积问题，避免对模型能力作超出事实的扩展性表述。",
            "在系统层面，本文通过 FastAPI、React 与常驻推理引擎构建了可稳定运行的交通流量预测系统，并进一步补充了 SQLite 持久化设计、容器化部署方案、自动化测试与量化一致性验证。需要如实说明的是，当前实现仍是面向大规模时空交通数据场景的单节点演示版本，而不是已经完成的分布式生产系统；但其数据结构、接口口径和部署路径已经为后续向多服务架构扩展奠定了基础。总体而言，本文完成的是一个围绕交通流量预测主线、兼顾模型理解、工程落地与论文规范性的本科毕业设计系统。",
        ],
    )

    replace_section(
        doc,
        "7.2.1 数据与模型层面的改进",
        [
            "当前系统主线使用 PEMSD4 数据集，已经能够较好支撑毕业设计展示。但如果进一步提升泛化能力，后续可以从两个方向继续扩展。其一是接入更多真实交通流量数据集，开展跨数据集或跨区域实验；其二是将更多外部因素以标准特征形式接入训练，而不仅限于在线场景调节。这样能够让模型对极端天气、特殊活动日等场景有更强适应能力。",
            "模型层面还可以继续比较 AdpSTGCN 这类自适应多视图图卷积模型[20]、MoGERNN 这类面向未观测点位的归纳式预测模型[23]，以及引入因果趋势约束的 SCTN 框架[17]，并结合最新 STGNN 综述对模型分类和评价维度进行持续补充[24]。对于毕业设计阶段而言，本文选择保持主线聚焦，没有继续扩展多个模型并存，但这并不妨碍后续在研究层面继续深入。",
        ],
    )

    table = doc.tables[3]
    ensure_table_columns(table, 5)
    update_table_rows(
        table,
        [
            ["用例ID", "测试模块", "输入/条件", "预期结果", "实际结果"],
            ["TC-01", "模型训练与评估", "加载稳定权重与配置快照", "可复现实验指标并完成 AGCRN/GRU 对比", "通过；AGCRN 平均 RMSE 34.279，优于 GRU 36.166"],
            ["TC-02", "交通流量预测", "提交 12 步 /api/predict 请求", "返回曲线、KPI、热力图与记录 ID", "通过；字段完整并可刷新前端"],
            ["TC-03", "情景推演", "提高 congestion_index 或 rainfall_mm", "pressure_score 与 KPI 同步变化", "通过；拥堵 3→9 时压力 0.264821→0.408821"],
            ["TC-04", "智能决策", "触发 /api/llm_decision", "返回建议文本、优化系数与历史记录 ID", "通过；平均压降约 4.055%"],
            ["TC-05", "容灾回退", "禁用真实提供方或启用 mock", "AI 失败不影响主预测链路", "通过；fallback 状态可识别"],
            ["TC-06", "缓存命中", "连续发送相同预测请求", "cache_hit=true 且延迟明显下降", "通过；平均 21.959 ms，P95 24.905 ms"],
            ["TC-07", "并发性能", "5 线程发送 10 次预测请求", "平均响应时间低于 500 ms", "通过；平均 415.603 ms，P95 512.582 ms"],
            ["TC-08", "自动化回归", "运行 7 项 unittest + TestClient 用例", "核心工具函数与接口断言全部通过", "通过；7/7 用例通过"],
        ],
    )

    references = [
        "参考文献：",
        "[1] Chen H, Huang J, Lu Y, et al. Multi-scale spatio-temporal graph neural network for urban traffic flow prediction[J]. Scientific Reports, 2025, 15:26732. DOI:10.1038/s41598-025-11072-0.",
        "[2] Jin G, Liang Y, Fang Y, et al. Spatio-Temporal Graph Neural Networks for Predictive Learning in Urban Computing: A Survey[J]. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(10):5388-5408. DOI:10.1109/TKDE.2023.3333824.",
        "[3] Zheng Y, Capra L, Wolfson O, et al. Urban Computing: Concepts, Methodologies, and Applications[J]. ACM Transactions on Intelligent Systems and Technology, 2014, 5(3):1-55. DOI:10.1145/2629592.",
        "[4] Feng J, Du C, Mu Q. Traffic Flow Prediction Based on Federated Learning and Spatio-Temporal Graph Neural Networks[J]. ISPRS International Journal of Geo-Information, 2024, 13(6):210. DOI:10.3390/ijgi13060210.",
        "[5] Lv Y, Duan Y, Kang W, et al. Traffic Flow Prediction With Big Data: A Deep Learning Approach[J]. IEEE Transactions on Intelligent Transportation Systems, 2015, 16(2):865-873. DOI:10.1109/TITS.2014.2345663.",
        "[6] Tedjopurnomo D A, Bao Z, Zheng B, et al. A Survey on Modern Deep Neural Network for Traffic Prediction: Trends, Methods and Challenges[J]. IEEE Transactions on Knowledge and Data Engineering, 2022, 34(4):1544-1561. DOI:10.1109/TKDE.2020.3001195.",
        "[7] Zheng Y, Liu Y, Yuan J, et al. Urban Computing with Taxicabs[C]//Proceedings of the 13th ACM International Conference on Ubiquitous Computing. New York: ACM, 2011:89-98. DOI:10.1145/2030112.2030126.",
        "[8] Li Y, Yu R, Shahabi C, et al. Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting[EB/OL]. 2017-07-06. https://arxiv.org/abs/1707.01926. DOI:10.48550/arXiv.1707.01926.",
        "[9] 刘明宇, 吴建平, 王钰博, 等. 基于深度学习的交通流量预测[J]. 系统仿真学报, 2018, 30(11):4129-4136,4144. DOI:10.16182/j.issn1004731x.joss.201811007.",
        "[10] Jiang W, Luo J. Graph Neural Network for Traffic Forecasting: A Survey[J]. Expert Systems with Applications, 2022, 207:117921.",
        "[11] 郭德. 城市短期交通流量预测[D]. 济南: 山东大学, 2018.",
        "[12] 田楚杰. 神经网络在时间序列与时空序列流量预测中的应用与研究[D]. 北京: 北京邮电大学, 2021.",
        "[13] Williams B M, Hoel L A. Modeling and Forecasting Vehicular Traffic Flow as a Seasonal ARIMA Process: Theoretical Basis and Empirical Results[J]. Journal of Transportation Engineering, 2003, 129(6):664-672. DOI:10.1061/(ASCE)0733-947X(2003)129:6(664).",
        "[14] Wang J, Ji J, Jiang Z, et al. Traffic Flow Prediction Based on Spatiotemporal Potential Energy Fields[J]. IEEE Transactions on Knowledge and Data Engineering, 2023, 35:9073-9087.",
        "[15] Zheng C, Fan X, Wang C, et al. GMAN: A Graph Multi-Attention Network for Traffic Prediction[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2020, 34(1):1234-1241.",
        "[16] 罗向龙, 焦琴琴, 牛力瑶, 等. 基于深度学习的短时交通流预测[J]. 计算机应用研究, 2017, 34(1):4. DOI:10.3969/j.issn.1001-3695.2017.01.018.",
        "[17] Feng X, Sheng L, Zhu L, et al. Traffic Flow Prediction in Complex Transportation Networks via a Spatiotemporal Causal-Trend Network[J]. Mathematics, 2026, 14(3):443. DOI:10.3390/math14030443.",
        "[18] Zheng C, Fan X, Pan S, et al. Spatio-Temporal Joint Graph Convolutional Networks for Traffic Forecasting[J]. IEEE Transactions on Knowledge and Data Engineering, 2024, 36(1):372-385. DOI:10.1109/TKDE.2023.3284156.",
        "[19] Yu B, Yin H, Zhu Z. Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting[C]//Proceedings of the Twenty-Seventh International Joint Conference on Artificial Intelligence. Stockholm: IJCAI, 2018:3634-3640.",
        "[20] Zhang X, Chen X, Tang H, et al. AdpSTGCN: Adaptive Spatial-Temporal Graph Convolutional Network for Traffic Forecasting[J]. Knowledge-Based Systems, 2024, 301:112295. DOI:10.1016/j.knosys.2024.112295.",
        "[21] Bai L, Yao L, Li C, et al. Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting[C]//Advances in Neural Information Processing Systems. Red Hook: Curran Associates, 2020:17804-17815.",
        "[22] Chen C, Petty K, Skabardonis A, et al. Freeway Performance Measurement System: Mining Loop Detector Data[J]. Transportation Research Record, 2001, 1748(1):96-102.",
        "[23] Zhou Q, Zhang Y, Makridis M A, et al. MoGERNN: An Inductive Traffic Predictor for Unobserved Locations[J]. Transportation Research Part C: Emerging Technologies, 2025, 174:105080. DOI:10.1016/j.trc.2025.105080.",
        "[24] Capone V, Casolaro A, Camastra F. Spatio-temporal Prediction Using Graph Neural Networks: A Survey[J]. Neurocomputing, 2025, 643:130400. DOI:10.1016/j.neucom.2025.130400.",
    ]
    replace_range(
        doc,
        lambda p: p.text.strip() == "参考文献：",
        lambda p: p.text.strip() == "致　　谢",
        references,
    )

    replace_media_image(doc, "/word/media/image8.png", DECISION_IMAGE)

    doc.save(OUTPUT_DOCX)


if __name__ == "__main__":
    main()
