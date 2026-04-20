from __future__ import annotations

import re
import shutil
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph


BASE_NAME = "初稿6_按原格式精修版.docx"
OUTPUT_NAME = "初稿7_按学校规范与导师意见精修版.docx"


CN_ABSTRACT = (
    "针对传统交通分析方法难以兼顾短时交通预测、场景调节与可视化决策的问题，"
    "本文设计并实现了一套基于大数据的城市交通流量预测系统。系统以PEMSD4真实"
    "交通数据集为基础，选用AGCRN作为核心时空预测模型，构建了“离线训练、在线"
    "推理、接口服务、前端展示、智能决策”的完整实现链路。后端基于Python、"
    "PyTorch与FastAPI完成模型封装和服务部署，前端基于React实现参数交互与结果"
    "可视化。实验结果表明，AGCRN在平均误差和拟合度指标上优于GRU基线，系统稳态"
    "单次预测响应时间约为110.9 ms，能够满足城市短时交通流量预测与情景推演的基本"
    "需求，并为交通预测类本科毕业设计提供可复现的工程实现参考。"
)

CN_KEYWORDS = "交通流量预测；AGCRN；FastAPI；智能交通；可视化分析"

EN_ABSTRACT = (
    "To address the difficulty of integrating short-term traffic forecasting, scenario "
    "adjustment, and visual decision support into one practical workflow, this thesis "
    "designs and implements an urban traffic flow prediction system based on big data. "
    "Using the PEMSD4 real-world dataset, the system adopts AGCRN as the core "
    "spatiotemporal forecasting model and builds a complete pipeline covering offline "
    "training, online inference, API services, frontend visualization, and intelligent "
    "decision support. The backend is implemented with Python, PyTorch, and FastAPI, "
    "while the frontend is built with React for parameter interaction and result "
    "presentation. Experimental results show that AGCRN outperforms the GRU baseline on "
    "average error and goodness-of-fit metrics, and the deployed system keeps the "
    "steady-state latency of a single prediction around 110.9 ms. The system satisfies "
    "the basic requirements of short-term urban traffic forecasting and scenario "
    "simulation, and provides a reproducible engineering reference for undergraduate "
    "thesis projects in this area."
)

EN_KEYWORDS = (
    "traffic flow prediction; AGCRN; FastAPI; intelligent transportation; visual analytics"
)

SECTION_11 = [
    "随着我国城镇化进程的持续推进，城市机动车保有量不断增长，路网交通供需矛盾日益凸显。"
    "早晚高峰拥堵、极端天气扰动、大型活动集聚、道路施工与突发事故等场景，均可能在较短时间"
    "内引发区域交通流的明显波动[1][2][3][4][5]。传统交通管理方式更多依赖固定时段统计报表"
    "与实时监控画面，难以对未来一小时内的短时交通变化进行稳定预判，也难以基于预测结果提前"
    "制定分流管控与信号优化措施。",
    "随着感知设备和道路监测网络的持续完善，城市交通系统已经能够以分钟级间隔采集流量、速度、"
    "占有率等多类时序数据[3][6][7]。这意味着交通管理已从“数据稀缺”逐步转向“数据驱动”阶段。"
    "交通流量预测本质上属于典型的时空序列预测问题，其既存在同一节点沿时间维度的强自相关性，"
    "也存在路网节点之间的空间传播与联动效应[2][5][8][9]。因此，如何同时刻画时间依赖与空间依赖，"
    "成为该领域研究的核心问题。",
    "从方法演进来看，传统统计模型在规律稳定的小规模场景中仍具有一定解释优势，但面对非线性、"
    "强扰动和多节点联动的真实路网环境时，往往难以取得理想效果。近年来，面向交通网络的深度"
    "学习模型与时空图神经网络逐渐成为研究热点，其目标正是更充分地挖掘交通数据中的复杂时空"
    "关联[2][5][8][9][10]。",
    "不过，现有研究仍更多聚焦于模型结构优化和离线指标提升，许多工作止步于训练结果与误差对比，"
    "尚未将预测能力进一步封装为可交互、可调用、可解释的工程化系统[2][10]。对于软件工程专业"
    "本科毕业设计而言，仅完成算法实验尚不足以完整体现系统分析、模块设计、接口组织与可视化"
    "实现等综合能力。基于此，本文围绕城市短时交通流量预测主任务，构建一套集模型训练、在线"
    "推理、情景推演、可视化分析与智能决策于一体的可运行系统。",
    "本文工作的意义主要体现在三个方面。第一，从工程落地角度看，本文将交通流量预测能力由离线"
    "实验扩展到在线服务调用场景，使模型结果能够真正被系统接口和页面交互使用；第二，从系统"
    "易用性角度看，本文通过图表、指标卡片与趋势对比将预测结果转化为直观信息，降低了非算法"
    "背景用户的理解门槛；第三，从决策支撑角度看，本文在预测结果之上补充了结构化建议生成能力，"
    "实现了从“数值预测”到“辅助分析”的能力延伸。"
]

SECTION_12_INTRO = (
    "围绕交通流量预测问题，现有研究大体可以归纳为传统统计方法、深度学习时序模型、时空图神经"
    "网络模型以及系统化落地研究四类。为便于后文展开比较，表1-1对主流方法的特点进行了归纳。"
)

TABLE_11 = [
    ["研究类别", "核心代表方法", "核心优势", "主要局限性", "参考文献"],
    ["传统统计方法", "历史平均法、ARIMA、卡尔曼滤波", "结构简单、可解释性较强、计算成本较低", "难以刻画复杂非线性特征，对空间关联建模能力不足", "[11][12][13]"],
    ["深度学习时序模型", "LSTM、GRU、Seq2Seq", "能够学习时间维度的非线性依赖，适合波动序列", "通常按单节点建模，难以显式刻画路网空间传播关系", "[5][16][17]"],
    ["时空图神经网络模型", "DCRNN、STGCN、AGCRN", "可同时融合时间与空间依赖，预测精度较高", "部分模型依赖预定义图结构，部署与服务化封装较复杂", "[8][19][21]"],
    ["系统化落地研究", "预测平台、可视化系统、决策分析系统", "能够支持结果展示、交互调用与业务解释", "不少研究仍停留在静态展示层面，预测与决策闭环不足", "[10][24]"],
]

REWRITE_121_1 = (
    "早期交通预测研究大多基于统计分析方法展开，例如历史平均法、指数平滑法、ARIMA 类模型、"
    "卡尔曼滤波等[2][11][12][13]。这些方法有一个共同特点：结构相对简单，便于解释，适合在数据"
    "规模较小、变化规律较为稳定的场景中使用。例如，对于周期性明显且扰动较小的道路断面流量，"
    "基于历史平均的预测往往就能取得一定效果。ARIMA 类模型则通过对趋势、季节性和随机项进行"
    "建模来完成短期预测，在一些传统交通研究中被广泛采用。"
)

REWRITE_121_2 = (
    "然而，当交通数据呈现更强的非线性特征时，这类方法会暴露出明显局限[2][9][11][14]。首先，"
    "它们通常更擅长处理单个时间序列，对多节点、多区域之间的空间联动考虑不足。其次，统计模型"
    "对突发场景的适应能力有限，一旦出现强扰动或结构性变化，模型效果可能明显下降。对于现代城"
    "市交通系统而言，单个节点的流量变化并不是孤立事件，而是常常伴随整个路网局部传播效应，因"
    "此单纯依靠传统统计方法难以完整描述真实交通状态。"
)

REWRITE_221 = (
    "与 DCRNN[8] 相比，AGCRN 不需要完全依赖人工构造的扩散邻接矩阵；与 STGCN[19] 相比，"
    "AGCRN 在固定路网场景下更强调节点关系的自适应学习。结合图神经网络表示学习的相关理论可知，"
    "AGCRN 属于兼顾时空依赖建模与节点关系自适应构造的典型模型[25]。对于本文这种需要把模型封装"
    "为在线预测服务的系统而言，AGCRN 在模型表达能力、配置复杂度和系统集成难度之间取得了较好"
    "平衡，因此被选为核心预测模型。"
)

REWRITE_227_A = (
    "智能决策模块通过大语言模型接口生成解释性建议，但其职责并不是替代交通流量预测本身，而是"
    "对 AGCRN 输出的数值结果进行文本化分析与策略补充。也就是说，数值预测由 AGCRN 完成，文本"
    "建议与优化系数由智能决策接口生成，两者在系统中承担不同职责。为避免敏感信息泄露，系统在"
    "实现上通过本地配置文件或环境变量读取模型服务参数，而不将密钥直接写入业务代码。"
)

REWRITE_227_B = (
    "考虑到外部智能接口可能存在网络延迟、超时或调用失败等风险，系统进一步设计了容灾逻辑：当"
    "真实服务不可用时，后端不会中断主预测链路，而是自动切换到本地 mock 建议模式，并在返回"
    "字段中明确标识 is_fallback 与 fallback_reason。前端据此同步显示当前建议引擎状态，从而"
    "保证系统在答辩演示场景下仍具备稳定可用性。"
)

SECTION_31_INTRO = (
    "系统可行性分析从技术、操作、经济和安全四个维度展开，该组织方式符合软件工程项目需求分析"
    "的常见思路[26]。"
)

REWRITE_41 = (
    "在完成系统收敛后，本文将工程结构重新整理为“数据层、引擎层、服务层、展示层、决策层”五"
    "部分。其中，数据层负责组织真实流量数据和模拟场景数据；引擎层负责训练支撑、数据加载适配、"
    "模型实例化和缓存目录管理；服务层负责预测与建议接口；展示层负责图表、指标和交互页面；决策"
    "层负责生成文本化疏导建议及优化系数。这样划分后，训练支撑逻辑不会直接散落在业务入口文件中，"
    "系统结构更便于说明与维护，也更符合模块化、低耦合的软件工程设计思路[26]。"
)

REWRITE_52 = (
    "后端核心文件为 my_traffic_system/api_server.py。该文件通过 FastAPI 定义预测接口与智能"
    "决策接口，并负责组织配置快照、模型指标、场景参数和推理结果。预测请求首先由 PredictRequest "
    "模型完成字段校验与默认值填充，避免前端直接把不完整或类型不一致的参数送入推理层。与此同时，"
    "后端通过 _load_optional_settings 和 _load_runtime_metadata 等辅助逻辑统一处理本地配置、"
    "运行元数据与状态读取，使接口层能够在保持结构清晰的前提下承担预测服务职责，这种实现方式有助于"
    "提升系统可维护性与接口一致性[26]。"
)

REWRITE_61 = (
    "系统测试围绕模型有效性、功能正确性、工程可运行性和回归可验证性四个层面展开。模型有效性测试"
    "关注 AGCRN 在 PEMSD4 上的离线评估指标与超参数可复现性；功能正确性测试关注预测接口、场景推"
    "演、智能决策、可视化展示和容灾逻辑是否满足预期；工程可运行性测试关注接口响应时间、并发请求"
    "表现、缓存命中效果和重复启动稳定性；回归可验证性测试则关注核心工具函数与接口行为是否可以通"
    "过自动化测试持续复核。上述组织方式符合软件测试中功能测试、性能测试与回归测试相结合的基本"
    "思路[27]。"
)

SECTION_72_INTRO = (
    "结合时空图交通预测综述、图神经网络方法综述以及城市群体流动预测相关研究[28][29][30]，本文后续"
    "工作可主要从数据与模型、系统性能与稳定性、功能扩展三个方向继续展开。"
)

NEW_REFERENCES = [
    "张铭,银超,李雯睿.图神经网络导论[M].北京:机械工业出版社,2022.",
    "张海藩.软件工程[M].5版.北京:清华大学出版社,2019.",
    "朱少民.软件测试方法和技术[M].4版.北京:清华大学出版社,2021.",
    "Wang X, Ma Y, Wang Y. Traffic Flow Forecasting Based on Spatiotemporal Graph Neural Network: A Review[J]. IEEE Access, 2022, 10:58326-58346.",
    "Wu Z, Pan S, Chen F, et al. A Comprehensive Survey on Graph Neural Networks[J]. IEEE Transactions on Neural Networks and Learning Systems, 2021, 32(1):4-24.",
    "Zhang J, Zheng Y, Qi D. Deep Spatio-Temporal Residual Networks for Citywide Crowd Flows Prediction[C]//Proceedings of the Thirty-First AAAI Conference on Artificial Intelligence. Palo Alto: AAAI Press, 2017:1655-1661.",
]


def find_document(name: str) -> Path:
    base = Path("C:/Users/27336/Desktop")
    return next(base.rglob(name))


def clear_paragraph(paragraph: Paragraph) -> None:
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)


def add_text_with_citations(paragraph: Paragraph, text: str, default_font: str = "宋体") -> None:
    clear_paragraph(paragraph)
    for piece in re.split(r"(\[\d+\])", text):
        if not piece:
            continue
        run = paragraph.add_run(piece)
        run.font.name = "Times New Roman"
        run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), default_font)
        run.font.size = Pt(12)
        if re.fullmatch(r"\[\d+\]", piece):
            run.font.superscript = True


def add_labeled_text(
    paragraph: Paragraph,
    label: str,
    content: str,
    label_font: str,
    content_font: str,
    content_size: float = 12,
) -> None:
    clear_paragraph(paragraph)
    label_run = paragraph.add_run(label)
    label_run.bold = True
    label_run.font.name = "Times New Roman"
    label_run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), label_font)
    label_run.font.size = Pt(content_size)
    text_run = paragraph.add_run(content)
    text_run.font.name = "Times New Roman"
    text_run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), content_font)
    text_run.font.size = Pt(content_size)


def find_paragraph(doc: Document, predicate) -> Paragraph:
    for paragraph in doc.paragraphs:
        if predicate(paragraph):
            return paragraph
    raise ValueError("Paragraph not found")


def remove_paragraph(paragraph: Paragraph) -> None:
    paragraph._element.getparent().remove(paragraph._element)


def insert_paragraph_before(paragraph: Paragraph, style_name: str) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addprevious(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    new_para.style = style_name
    return new_para


def insert_paragraph_after(paragraph: Paragraph, style_name: str) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    new_para.style = style_name
    return new_para


def insert_table_after(paragraph: Paragraph, rows: int, cols: int) -> Table:
    table = paragraph._parent.add_table(rows=rows, cols=cols, width=Cm(16))
    paragraph._p.addnext(table._tbl)
    return table


def set_style_font(style, east_asia: str, latin: str, size: float, bold: bool | None = None) -> None:
    style.font.name = latin
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east_asia)


def set_paragraph_format(
    style,
    *,
    align=None,
    line_spacing: float | None = None,
    first_indent_pt: float | None = None,
    space_before_pt: float | None = None,
    space_after_pt: float | None = None,
) -> None:
    fmt = style.paragraph_format
    if align is not None:
        fmt.alignment = align
    if line_spacing is not None:
        fmt.line_spacing = line_spacing
    fmt.first_line_indent = Pt(first_indent_pt) if first_indent_pt is not None else None
    fmt.space_before = Pt(space_before_pt) if space_before_pt is not None else None
    fmt.space_after = Pt(space_after_pt) if space_after_pt is not None else None


def normalize_run_fonts(paragraph: Paragraph, east_asia: str, latin: str, size: float) -> None:
    for run in paragraph.runs:
        run.font.name = latin
        run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east_asia)
        run.font.size = Pt(size)


def update_styles(doc: Document) -> None:
    styles = doc.styles

    set_style_font(styles["Body Text"], "宋体", "Times New Roman", 12)
    set_paragraph_format(
        styles["Body Text"],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        line_spacing=1.5,
        first_indent_pt=24,
    )

    set_style_font(styles["Heading 1"], "黑体", "Times New Roman", 14)
    set_paragraph_format(
        styles["Heading 1"],
        align=WD_ALIGN_PARAGRAPH.LEFT,
        line_spacing=1.5,
        first_indent_pt=None,
        space_before_pt=10,
        space_after_pt=6,
    )

    set_style_font(styles["Heading 2"], "黑体", "Times New Roman", 12)
    set_paragraph_format(
        styles["Heading 2"],
        align=WD_ALIGN_PARAGRAPH.LEFT,
        line_spacing=1.5,
        first_indent_pt=None,
        space_before_pt=6,
        space_after_pt=6,
    )

    set_style_font(styles["Heading 3"], "宋体", "Times New Roman", 12)
    set_paragraph_format(
        styles["Heading 3"],
        align=WD_ALIGN_PARAGRAPH.LEFT,
        line_spacing=1.5,
        first_indent_pt=None,
        space_before_pt=0,
        space_after_pt=0,
    )

    set_style_font(styles["Caption"], "宋体", "Times New Roman", 10.5)
    set_paragraph_format(
        styles["Caption"],
        align=WD_ALIGN_PARAGRAPH.CENTER,
        line_spacing=1.5,
        first_indent_pt=None,
    )

    for name, east_asia, size, align, indent in [
        ("摘要正文", "宋体", 12, WD_ALIGN_PARAGRAPH.JUSTIFY, None),
        ("关键词正文", "楷体", 12, WD_ALIGN_PARAGRAPH.LEFT, None),
        ("英文摘要正文", "Times New Roman", 12, WD_ALIGN_PARAGRAPH.JUSTIFY, None),
        ("英文关键词正文", "Times New Roman", 12, WD_ALIGN_PARAGRAPH.LEFT, None),
        ("致谢标题", "黑体", 14, WD_ALIGN_PARAGRAPH.CENTER, None),
        ("致谢正文", "楷体", 12, WD_ALIGN_PARAGRAPH.JUSTIFY, 24),
        ("参考文献标题", "黑体", 14, WD_ALIGN_PARAGRAPH.LEFT, None),
        ("参考文献条目", "宋体", 12, WD_ALIGN_PARAGRAPH.LEFT, None),
    ]:
        style = styles[name]
        latin_font = "Times New Roman"
        set_style_font(style, east_asia, latin_font, size)
        set_paragraph_format(style, align=align, line_spacing=1.5, first_indent_pt=indent)


def apply_style_overrides(doc: Document) -> None:
    style_map = {
        "Body Text": ("宋体", "Times New Roman", 12, WD_ALIGN_PARAGRAPH.JUSTIFY, 24),
        "Heading 1": ("黑体", "Times New Roman", 14, WD_ALIGN_PARAGRAPH.LEFT, None),
        "Heading 2": ("黑体", "Times New Roman", 12, WD_ALIGN_PARAGRAPH.LEFT, None),
        "Heading 3": ("宋体", "Times New Roman", 12, WD_ALIGN_PARAGRAPH.LEFT, None),
        "Caption": ("宋体", "Times New Roman", 10.5, WD_ALIGN_PARAGRAPH.CENTER, None),
        "致谢标题": ("黑体", "Times New Roman", 14, WD_ALIGN_PARAGRAPH.CENTER, None),
        "致谢正文": ("楷体", "Times New Roman", 12, WD_ALIGN_PARAGRAPH.JUSTIFY, 24),
        "参考文献标题": ("黑体", "Times New Roman", 14, WD_ALIGN_PARAGRAPH.LEFT, None),
        "参考文献条目": ("宋体", "Times New Roman", 12, WD_ALIGN_PARAGRAPH.LEFT, None),
    }

    for paragraph in doc.paragraphs:
        name = paragraph.style.name
        if name not in style_map:
            continue
        east_asia, latin, size, align, indent = style_map[name]
        paragraph.paragraph_format.line_spacing = 1.5
        paragraph.alignment = align
        paragraph.paragraph_format.first_line_indent = Pt(indent) if indent is not None else None
        normalize_run_fonts(paragraph, east_asia, latin, size)


def replace_block(doc: Document, start_text: str, end_text: str, new_paragraphs: list[str]) -> None:
    start = find_paragraph(doc, lambda p: p.text.strip() == start_text)
    end = find_paragraph(doc, lambda p: p.text.strip() == end_text)
    paragraphs = []
    capture = False
    for paragraph in doc.paragraphs:
        if paragraph._p == start._p:
            capture = True
            continue
        if paragraph._p == end._p:
            break
        if capture:
            paragraphs.append(paragraph)
    for index, text in enumerate(new_paragraphs):
        if index < len(paragraphs):
            paragraph = paragraphs[index]
        else:
            paragraph = insert_paragraph_before(end, "Body Text")
            paragraphs.append(paragraph)
        paragraph.style = "Body Text"
        add_text_with_citations(paragraph, text)
    for paragraph in paragraphs[len(new_paragraphs) :]:
        remove_paragraph(paragraph)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.first_line_indent = None
    clear_paragraph(paragraph)
    for piece in re.split(r"(\[\d+\])", text):
        if not piece:
            continue
        run = paragraph.add_run(piece)
        run.font.name = "Times New Roman"
        run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(10.5)
        if bold:
            run.bold = True
        if re.fullmatch(r"\[\d+\]", piece):
            run.font.superscript = True


def set_cell_border(cell, **kwargs) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("left", "top", "right", "bottom"):
        edge_data = kwargs.get(edge)
        if edge_data is None:
            continue
        tag = f"w:{edge}"
        element = tc_borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            tc_borders.append(element)
        for key, value in edge_data.items():
            element.set(qn(f"w:{key}"), str(value))


def make_three_line_table(table: Table) -> None:
    rows = len(table.rows)
    cols = len(table.columns)
    for r in range(rows):
        for c in range(cols):
            border = {
                "left": {"val": "nil"},
                "right": {"val": "nil"},
                "top": {"val": "nil"},
                "bottom": {"val": "nil"},
            }
            if r == 0:
                border["top"] = {"val": "single", "sz": "8", "space": "0", "color": "000000"}
                border["bottom"] = {"val": "single", "sz": "8", "space": "0", "color": "000000"}
            if r == rows - 1:
                border["bottom"] = {"val": "single", "sz": "8", "space": "0", "color": "000000"}
            set_cell_border(table.cell(r, c), **border)


def fix_figure_table_spacing(doc: Document) -> None:
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        text = re.sub(r"图(\d+)\.\s+(\d+)", r"图\1.\2", text)
        text = re.sub(r"表(\d+)-\s+(\d+)", r"表\1-\2", text)
        if text != paragraph.text:
            clear_paragraph(paragraph)
            run = paragraph.add_run(text)
            run.font.name = "Times New Roman"
            run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
            run.font.size = Pt(10.5)


def update_front_matter(doc: Document) -> None:
    cn_abs = find_paragraph(doc, lambda p: p.text.strip().startswith("摘"))
    cn_kw = find_paragraph(doc, lambda p: p.text.strip().startswith("关键词"))
    add_labeled_text(cn_abs, "摘　　要：", CN_ABSTRACT, "黑体", "宋体")
    cn_abs.style = "摘要正文"
    add_labeled_text(cn_kw, "关键词：", CN_KEYWORDS, "黑体", "楷体")
    cn_kw.style = "关键词正文"

    paragraph = cn_abs._p.getnext()
    while paragraph is not None and paragraph != cn_kw._p:
        next_paragraph = paragraph.getnext()
        paragraph.getparent().remove(paragraph)
        paragraph = next_paragraph

    en_title = find_paragraph(
        doc, lambda p: p.text.strip() == "Urban traffic flow prediction system based on big data"
    )
    en_title.text = "Urban Traffic Flow Prediction System Based on Big Data"

    en_school = find_paragraph(doc, lambda p: "School of Computer Science" in p.text)
    en_school.text = (
        "School of Computer Science and Software Engineering, Nanjing University of "
        "Information Science and Technology, Nanjing 210044, China"
    )

    en_abs = find_paragraph(doc, lambda p: p.text.strip().startswith("Abstract:"))
    en_kw = find_paragraph(doc, lambda p: p.text.strip().startswith("Key words:"))
    add_labeled_text(en_abs, "Abstract: ", EN_ABSTRACT, "Times New Roman", "Times New Roman")
    en_abs.style = "英文摘要正文"
    add_labeled_text(en_kw, "Key words: ", EN_KEYWORDS, "Times New Roman", "Times New Roman")
    en_kw.style = "英文关键词正文"

    paragraph = en_abs._p.getnext()
    while paragraph is not None and paragraph != en_kw._p:
        next_paragraph = paragraph.getnext()
        paragraph.getparent().remove(paragraph)
        paragraph = next_paragraph


def update_chapter_one(doc: Document) -> None:
    replace_block(doc, "1.1 课题背景和意义", "1.2 国内外研究现状", SECTION_11)

    heading_121 = find_paragraph(doc, lambda p: p.text.strip() == "1.2.1 传统交通预测方法")
    intro = insert_paragraph_before(heading_121, "Body Text")
    add_text_with_citations(intro, SECTION_12_INTRO)
    caption = insert_paragraph_after(intro, "Caption")
    caption.add_run("表1-1 交通流量预测主流方法对比分析")

    table = insert_table_after(caption, len(TABLE_11), len(TABLE_11[0]))
    table.autofit = True
    for row_idx, row in enumerate(TABLE_11):
        for col_idx, value in enumerate(row):
            set_cell_text(table.cell(row_idx, col_idx), value, bold=(row_idx == 0))
    make_three_line_table(table)

    para_121_1 = find_paragraph(doc, lambda p: p.text.strip().startswith("早期交通预测研究大多基于统计分析方法展开"))
    add_text_with_citations(para_121_1, REWRITE_121_1)
    para_121_2 = find_paragraph(doc, lambda p: p.text.strip().startswith("然而，当交通数据呈现更强的非线性特征时"))
    add_text_with_citations(para_121_2, REWRITE_121_2)


def update_chapter_two(doc: Document) -> None:
    heading = find_paragraph(doc, lambda p: p.text.strip() == "2.2.7 DeepSeek 接口与容灾机制")
    heading.text = "2.2.7 智能决策接口与容灾机制"

    paragraph_a = find_paragraph(doc, lambda p: p.text.strip().startswith("智能决策模块当前默认基于"))
    add_text_with_citations(paragraph_a, REWRITE_227_A)

    paragraph_b = find_paragraph(doc, lambda p: p.text.strip().startswith("考虑到外部接口存在网络延迟"))
    add_text_with_citations(paragraph_b, REWRITE_227_B)

    agcrn_paragraph = find_paragraph(doc, lambda p: p.text.strip().startswith("与 DCRNN"))
    add_text_with_citations(agcrn_paragraph, REWRITE_221)


def update_chapter_three_to_six(doc: Document) -> None:
    heading_311 = find_paragraph(doc, lambda p: p.text.strip() == "3.1.1 技术可行性分析")
    intro_31 = insert_paragraph_before(heading_311, "Body Text")
    add_text_with_citations(intro_31, SECTION_31_INTRO)

    paragraph_41 = find_paragraph(doc, lambda p: p.text.strip().startswith("在完成系统收敛后"))
    add_text_with_citations(paragraph_41, REWRITE_41)

    paragraph_52 = find_paragraph(doc, lambda p: p.text.strip().startswith("后端核心文件为 my_traffic_system/api_server.py"))
    add_text_with_citations(paragraph_52, REWRITE_52)

    paragraph_61 = find_paragraph(doc, lambda p: p.text.strip().startswith("系统测试围绕模型有效性"))
    add_text_with_citations(paragraph_61, REWRITE_61)


def update_chapter_seven(doc: Document) -> None:
    heading_721 = find_paragraph(doc, lambda p: p.text.strip() == "7.2.1 数据与模型层面的改进")
    heading_72 = insert_paragraph_before(heading_721, "Heading 2")
    heading_72.text = "7.2 未来工作展望"
    intro = insert_paragraph_after(heading_72, "Body Text")
    add_text_with_citations(intro, SECTION_72_INTRO)

    duplicate = find_paragraph(doc, lambda p: p.text.strip().startswith("模型层面也可以继续比较其他适合交通流量预测的结构"))
    remove_paragraph(duplicate)


def update_references(doc: Document) -> None:
    title = find_paragraph(doc, lambda p: p.style.name == "参考文献标题")
    title.text = "参考文献"

    ref_paragraphs = []
    capture = False
    for paragraph in doc.paragraphs:
        if paragraph._p == title._p:
            capture = True
            continue
        if capture:
            if paragraph.style.name == "致谢标题":
                break
            if paragraph.style.name == "参考文献条目":
                ref_paragraphs.append(paragraph)

    last_ref = ref_paragraphs[-1]
    for ref_text in NEW_REFERENCES:
        new_element = deepcopy(last_ref._p)
        last_ref._p.addnext(new_element)
        last_ref = Paragraph(new_element, last_ref._parent)
        last_ref.style = "参考文献条目"
        clear_paragraph(last_ref)
        run = last_ref.add_run(ref_text)
        run.font.name = "Times New Roman"
        run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(12)


def update_sections(doc: Document) -> None:
    for index, section in enumerate(doc.sections, start=1):
        if index in (1, 2):
            section.top_margin = Cm(2.5)
            section.bottom_margin = Cm(2.5)
            section.left_margin = Cm(2.5)
            section.right_margin = Cm(2.5)
            header = section.header
            for paragraph in header.paragraphs:
                paragraph.text = ""
        else:
            section.top_margin = Cm(2.1)
            section.bottom_margin = Cm(2.5)
            section.left_margin = Cm(2.5)
            section.right_margin = Cm(2.5)
            header = section.header
            if header.paragraphs:
                header.paragraphs[0].text = "南京信息工程大学本科毕业论文（设计）"
                header.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER


def main() -> None:
    source = find_document(BASE_NAME)
    target = source.with_name(OUTPUT_NAME)
    shutil.copy2(source, target)

    doc = Document(str(target))
    update_styles(doc)
    update_front_matter(doc)
    update_chapter_one(doc)
    update_chapter_two(doc)
    update_chapter_three_to_six(doc)
    update_chapter_seven(doc)
    update_references(doc)
    fix_figure_table_spacing(doc)
    update_sections(doc)
    apply_style_overrides(doc)
    doc.save(str(target))
    print(target)


if __name__ == "__main__":
    main()
