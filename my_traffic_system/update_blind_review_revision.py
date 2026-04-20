from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


SOURCE_DOCX = Path(r"C:\Users\27336\Desktop\毕设\初稿\初稿5.docx")
OUTPUT_DOCX = Path(r"C:\Users\27336\Desktop\毕设\初稿\初稿6_盲审修改版.docx")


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


def replace_range(doc: Document, start_predicate, end_predicate, new_paragraphs: list[str]) -> None:
    paragraphs = doc.paragraphs
    start_index = find_paragraph_index(doc, start_predicate)
    end_index = find_paragraph_index(doc, end_predicate)
    if end_index <= start_index:
        raise ValueError("End paragraph must be located after start paragraph.")

    start_paragraph = paragraphs[start_index]
    body_style = start_paragraph.style

    set_paragraph_text(start_paragraph, new_paragraphs[0])
    for paragraph in list(doc.paragraphs[start_index + 1:end_index]):
        remove_paragraph(paragraph)

    anchor = start_paragraph
    for text in new_paragraphs[1:]:
        anchor = insert_paragraph_after(anchor, text, body_style)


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

    next_style = paragraphs[start_index + 1].style if start_index + 1 < len(paragraphs) else paragraphs[start_index].style
    for paragraph in list(doc.paragraphs[start_index + 1:end_index]):
        remove_paragraph(paragraph)

    anchor = doc.paragraphs[start_index]
    for text in new_paragraphs:
        anchor = insert_paragraph_after(anchor, text, next_style)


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

    replace_range(
        doc,
        lambda p: p.text.strip().startswith("摘　　要:"),
        lambda p: p.text.strip().startswith("关键词："),
        [
            "摘　　要:针对传统交通分析方法难以支持短时交通状态预测、场景调节与结果展示一体化应用的问题，本文设计并实现了一套基于真实交通数据的城市交通流量预测系统。系统以 PEMSD4 数据集为基础，以 AGCRN 为核心时空预测模型，围绕“离线训练、权重导出、常驻推理、接口服务、前端展示、智能决策”构建完整的软件实现链路。后端采用 Python、PyTorch 与 FastAPI 实现模型管理、在线推理和结果组织；前端采用 React、Vite 与 TypeScript 实现参数调节、指标展示、流量曲线对比和建议输出。",
            "在模型与在线推理关系上，本文将交通流量预测定义为唯一主任务，输入窗口长度为 12，输出窗口长度为 12，节点规模为 307，对应“输入过去 1 小时、预测未来 1 小时”的任务设置。需要说明的是，降雨量、活动密集度和拥堵状态等外部参数并未直接作为 AGCRN 训练特征参与监督学习，而是在在线推理阶段先构造场景画像和输入窗口扰动，再调用固定权重模型完成推理。因此，情景推演模块的本质是“在线场景构造 + 固定模型推理”，而不是重新训练模型或直接改变模型参数。",
            "实验与测试结果表明，AGCRN 在 PEMSD4 测试集上的平均 masked MAE 为 22.318，平均 masked RMSE 为 34.279，平均 masked MAPE 为 16.22%，平均 R² 为 0.9515，平均 EVAR 为 0.9517。以基础循环神经网络 GRU 作为对照时，AGCRN 的平均 masked RMSE 下降了 5.22%，平均 R² 由 0.9419 提升到 0.9515。系统稳态单次预测平均响应时间约为 110.9 ms，缓存命中请求平均响应时间约为 20.3 ms，5 并发条件下请求平均响应时间约为 416.9 ms，说明系统具备较好的工程可运行性。本文工作能够为交通预测类本科毕业设计提供一个较完整、可复现且表述严谨的系统实现案例。",
        ],
    )
    replace_range(
        doc,
        lambda p: p.text.strip().startswith("关键词："),
        lambda p: p.text.strip().startswith("Urban traffic flow prediction system based on big data"),
        ["关键词：交通流量预测；AGCRN；时空预测；FastAPI；可视化分析"],
    )
    replace_range(
        doc,
        lambda p: p.text.strip().startswith("Abstract:"),
        lambda p: p.text.strip().startswith("Key words:"),
        [
            "Abstract:To address the difficulty of integrating short-term traffic forecasting, scenario adjustment, and visual analysis into one practical system, this thesis designs and implements an urban traffic flow prediction system based on the PEMSD4 real-world dataset. The system adopts AGCRN as the core spatiotemporal forecasting model and organizes the full workflow of offline training, weight export, persistent inference, API service, frontend visualization, and intelligent decision support. The backend is implemented with Python, PyTorch, and FastAPI, while the frontend is built with React, Vite, and TypeScript.",
            "The forecasting task is defined strictly as traffic flow prediction. The model uses a 12-step input window and produces the next 12 steps on a 307-node traffic network. Rainfall, event density, and congestion parameters are not directly used as supervised training features; instead, they are transformed into an online scenario profile and an adjusted input window before inference. Experimental results show that the average masked MAE is 22.318, the average masked RMSE is 34.279, the average masked MAPE is 16.22%, the average R² is 0.9515, and the average EVAR is 0.9517. Compared with a GRU baseline, AGCRN achieves lower average error and higher average goodness-of-fit. The deployed system keeps the steady-state prediction latency around 110.9 ms and the cache-hit latency around 20.3 ms in local tests, which demonstrates good engineering usability for an undergraduate software project.",
        ],
    )
    replace_range(
        doc,
        lambda p: p.text.strip().startswith("Key words:"),
        lambda p: p.text.strip().startswith("目　　录"),
        ["Key words: traffic flow prediction; AGCRN; spatiotemporal forecasting; FastAPI; visualization"],
    )

    replace_section(
        doc,
        "1.2.2 深度学习与时空预测模型",
        [
            "随着深度学习技术的发展，LSTM、GRU 等循环神经网络被引入交通预测领域[5][9][12][15][16]。这类方法的主要优势在于可以较好地学习时间维度上的非线性依赖关系，相比传统统计模型更适合处理波动较大的交通序列。然而，它们通常把每个监测点视为相互独立的时间序列，难以显式刻画节点之间的空间传播关系。当路网中存在明显的上下游联动和区域扩散效应时，仅依靠时间递归结构往往不足以充分描述真实交通状态。",
            "为弥补循环网络在空间建模上的不足，研究者进一步提出了多种时空图模型。DCRNN[8]通过扩散卷积描述有向路网中的信息传播过程，适合处理具有明显方向性的交通流传播问题；STGCN[19]将图卷积与时间卷积结合，结构规则、训练效率较高，但对预定义邻接矩阵的依赖相对更强；AGCRN[21]则通过可学习节点嵌入构造自适应图结构，在不完全依赖人工固定邻接矩阵的前提下学习节点关联强度，更适合处理固定路网下隐含关联复杂、人工邻接难以完整表达的场景。",
            "从论文选型角度看，本文不仅需要模型在测试集上取得稳定指标，还要求模型能够方便地被封装为在线服务并长期驻留在系统中。与单纯的 GRU 基线相比，图模型能够显式利用路网空间关系；与过度依赖人工图结构的方案相比，AGCRN 在固定路网场景下兼顾了空间表达能力与部署复杂度。因此，本文最终选择 AGCRN 作为主模型，并在实验部分以 GRU 循环网络作为基础深度学习基线，用于验证引入自适应图结构后的收益。",
        ],
    )
    replace_section(
        doc,
        "1.2.3 系统化落地现状与不足",
        [
            "从工程实现角度看，当前不少研究工作已经提供了训练代码、公开数据集和指标对比，但真正将交通预测模型封装为可交互系统的成果仍然较少[2][10]。常见问题主要有四类：其一，论文只给出离线训练结果，缺少稳定接口和页面联调；其二，模型权重、配置文件和运行服务之间缺乏清晰的组织方式，更换模型或数据后容易出现链路断裂；其三，页面只能展示固定图表，难以支撑场景参数调节；其四，决策建议模块与预测结果脱节，无法说明建议是如何基于预测信息生成的。",
            "对于软件工程本科毕业设计而言，系统化落地的重要性并不低于模型指标本身。因为毕业设计既考察算法理解，也考察需求分析、模块分层、接口组织、异常处理和测试验证等工程能力。基于这一要求，本文不把工作停留在“单次训练 + 指标截图”的层面，而是围绕 AGCRN 训练主线、FastAPI 接口封装、常驻推理引擎、前端交互页面和智能决策模块构造完整闭环，并在论文中明确区分模型预测、场景构造和建议生成三类逻辑，避免概念混淆。",
        ],
    )

    replace_section(
        doc,
        "2.1.1 Python 与 PyTorch",
        [
            "系统后端与模型训练部分统一采用 Python 实现。选择 Python 的核心原因并非“开发方便”这一单一因素，而是因为数据处理、模型训练、接口服务和脚本运维都能够在同一语言生态内完成，有利于降低跨语言维护成本。对于需要同时完成算法实现和软件工程落地的本科毕业设计来说，统一技术栈可以显著减少环境切换、序列化转换和调试定位带来的复杂度。",
            "本文项目中，数据处理主要依赖 NumPy 和 pandas，模型训练与推理依赖 PyTorch。PyTorch 的动态图机制便于调试网络结构与推理链路，适合在论文撰写过程中反复核对张量维度、推理输出和异常边界。项目当前稳定运行环境包括 Python 3.10.11、PyTorch 2.6.0、NumPy 2.2.6 和 pandas 2.3.3。与此同时，训练脚本中还补充了 NumPy 兼容处理与 Ray 轻量兼容桩，以保证既有训练组件在当前环境下可以稳定复用。",
        ],
    )
    replace_section(
        doc,
        "2.1.2 Node.js 与 Vite",
        [
            "前端项目使用 Node.js 生态进行依赖管理和构建。选择该生态的原因在于 React、TypeScript 及图表库的主流构建工具均已在 Node.js 环境下形成成熟支持，可以较低成本完成组件开发、热更新调试和生产构建。对于需要频繁调整页面布局与交互细节的答辩展示型系统，前端开发效率直接影响最终交付质量。",
            "本文采用 Vite 作为前端构建工具，而没有继续使用较重的传统脚手架方案。Vite 在开发阶段具有更快的启动速度和热更新反馈，便于多轮迭代控制面板、KPI 卡片、主图和建议区布局。结合 TypeScript 的类型约束，前端能够与后端 JSON 接口保持较稳定的数据字段约定，从而降低前后端联调阶段的沟通成本。",
        ],
    )
    replace_section(
        doc,
        "2.1.3 开发辅助工具与运行脚本",
        [
            "为了降低系统启动和重复演示成本，项目补充了 start_system.ps1、stop_system.ps1、start_system.bat 和 stop_system.bat 四类脚本，用于统一拉起后端 FastAPI 服务与前端 Vite 服务，并将运行状态写入日志目录。这样做的目的在于把“环境准备”从论文展示主链路中剥离出去，使答辩和测试阶段可以更稳定地重复启动系统。",
            "此外，项目使用 Git 进行版本管理，并通过本地日志文件记录进程状态、端口占用和部分异常信息。上述工具虽然不直接提升模型预测精度，但会显著影响系统的可维护性、可复现实验能力和演示稳定性，因此在软件工程类论文中同样具有必要性。",
        ],
    )

    replace_section(
        doc,
        "2.2.1 AGCRN 模型",
        [
            "AGCRN 全称为 Adaptive Graph Convolutional Recurrent Network[21]，是一类面向交通时空序列预测任务的图卷积循环网络。设输入张量为 X∈R^(T×N×F)，其中 T 表示输入时间步数，N 表示节点数，F 表示单节点特征维数。本文任务设置中 T=12、N=307、F=1，对应过去 12 个 5 分钟时间片的交通流量输入；模型输出为 Y_hat∈R^(12×307×1)，表示未来 12 个时间步的流量预测结果。",
            "AGCRN 的关键在于通过可学习节点嵌入构造自适应图结构，而不是完全依赖人工预定义的固定邻接矩阵。若记节点嵌入矩阵为 E∈R^(N×d)，本文配置中 d=10，则可通过节点嵌入之间的相似关系构造自适应邻接矩阵 A_tilde，用于描述节点间潜在影响强度。该机制有助于捕捉“地理上不一定相邻但交通行为高度相关”的节点关系，这也是 AGCRN 区别于简单固定图结构方法的重要特征。",
            "在循环单元内部，AGCRN 以图卷积替代传统门控循环单元中的全连接变换，从而在门控更新中同时融合时间依赖和空间依赖。其更新过程可以概括为：z_t=σ(GCN_A([x_t,h_(t-1)]))，r_t=σ(GCN_A([x_t,h_(t-1)]))，h_t_bar=tanh(GCN_A([x_t,r_t⊙h_(t-1)]))，最终 h_t=z_t⊙h_(t-1)+(1-z_t)⊙h_t_bar。本文导出的稳定配置中，rnn_units=64、num_layers=2、cheb_order=2、learning_rate=0.003、batch_size=64、max_epoch=30，上述参数共同决定了模型容量和训练收敛速度。",
            "与 DCRNN[8] 相比，AGCRN 不需要完全依赖人工构造的扩散邻接矩阵；与 STGCN[19] 相比，AGCRN 在固定路网场景下更强调节点关系的自适应学习。对于本文这种需要把模型封装为在线预测服务的系统而言，AGCRN 在模型表达能力、配置复杂度和系统集成难度之间取得了较好的平衡，因此被选为核心预测模型。",
        ],
    )
    replace_section(
        doc,
        "2.2.3 FastAPI 框架",
        [
            "FastAPI 是 Python 生态中较适合构建数据接口型服务的 Web 框架。与更偏模板渲染的传统框架相比，FastAPI 更适合直接组织 JSON 请求与响应；与仅提供基础路由能力的轻量框架相比，FastAPI 在参数校验、类型提示和自动文档生成方面更完整。对于需要严格约束请求字段、保证前后端接口口径一致的毕业设计项目，这一点尤为重要。",
            "本文后端的 /api/predict 与 /api/llm_decision 两个核心接口均通过 Pydantic 模型约束输入结构，实现了请求参数、默认值和可选字段的统一管理。FastAPI 还便于后续扩展异步任务、跨域策略和错误处理逻辑，使接口层既能承担在线预测功能，又能维持较好的可维护性。",
        ],
    )
    replace_section(
        doc,
        "2.2.4 React 框架",
        [
            "React 是当前常用的组件化前端框架，适合构建交互逻辑较多、状态更新频繁的可视化页面。本文前端页面需要同时管理控制面板输入、KPI 卡片更新、折线图数据刷新、建议历史记录以及接口加载状态，如果将这些逻辑直接堆叠在单一页面模板中，后期维护成本会迅速上升。采用 React 组件化拆分后，控制面板、图表区域、指标区域和建议区域可以分别演化，页面结构更清晰。",
            "结合 TypeScript，前端还能够对接口返回的 prediction_timestamps、predictions、kpi_snapshot、spatial_heatmap 等字段建立静态类型约束，从而降低前后端联调时的字段错误风险。对答辩展示型系统而言，这种“组件边界清晰、数据流明确”的实现方式比单纯堆叠页面元素更符合软件工程项目的开发要求。",
        ],
    )

    replace_section(
        doc,
        "3.1.1 技术可行性分析",
        [
            "从技术基础看，本文系统的核心链路已经具备落地条件。训练阶段使用 AGCRN 与 PEMSD4 数据集完成离线训练与评估，输出稳定权重文件 agcrn_pemsd4_latest.m 及对应配置快照 agcrn_pemsd4_latest.json；在线阶段通过常驻推理引擎复用同一套模型结构、标准化器和缓存数据文件，不需要重新设计独立的推理框架。模型、接口和前端之间的数据字段也已经在代码中形成稳定约定，因此技术路线是闭环的。",
            "从运行环境看，项目既支持 GPU 训练，也支持 CPU 推理验证。当前测试环境中可用显卡为 NVIDIA GeForce RTX 3060 Laptop GPU，能够支撑 AGCRN 模型训练与评估；系统演示阶段则主要依赖本地持久化推理与 FastAPI 服务，稳态单次预测平均响应时间约为 110.9 ms，说明整体方案在现有硬件条件下是可行的。",
        ],
    )
    replace_section(
        doc,
        "3.1.2 操作可行性分析",
        [
            "系统面向的主要使用场景是课程答辩、实验演示和本科项目展示，因此操作流程必须简洁。当前版本中，用户启动系统后即可看到默认场景下的预测曲线和指标卡片；参数调节集中在左侧控制面板，常用参数数量控制在可理解范围内；AI 建议改为手动触发，避免把大模型调用延迟叠加到每一次参数变化之上。整体交互路径较短，便于在有限展示时间内完成主要功能演示。",
            "同时，统一启动脚本将前后端服务的启动过程标准化，减少了手工进入多个目录、重复输入命令和排查端口占用的操作成本。从实际测试情况看，系统可以在本地环境下重复启动和关闭，具备较好的演示可操作性。",
        ],
    )
    replace_section(
        doc,
        "3.1.3 经济可行性分析",
        [
            "项目主要依赖 Python、PyTorch、FastAPI、React、Vite 等开源工具，以及公开可获取的 PEMSD4 数据集，不需要额外采购商业授权软件或专用交通设备。开发、训练和演示均可在一台普通开发笔记本上完成，这与本科毕业设计资源条件相匹配。",
            "需要额外说明的是，智能决策模块在接入真实大模型接口时可能产生一定网络调用成本，因此系统设计中保留了本地 mock 容灾逻辑。这样既能满足功能展示要求，也能在不依赖持续外部付费调用的情况下完成论文答辩与系统验证。",
        ],
    )
    replace_section(
        doc,
        "3.1.4 安全性分析",
        [
            "安全性需求主要集中在三个方面。第一，外部接口密钥不能直接写入业务代码，因此系统通过 local_settings.json 或环境变量加载大模型 API 配置，并在日志中对密钥做脱敏处理；第二，前后端跨域来源需要可配置，因此后端提供了可控的 CORS 配置项；第三，当外部 AI 接口不可用时，主预测链路不能被拖垮，因此系统必须支持回退到本地 mock 建议模式，保证预测接口独立可用。",
            "从实现上看，当前系统已经具备上述基本安全控制能力。但由于系统仍属于答辩演示版本，尚未引入用户鉴权、细粒度权限控制和集中式日志审计机制，这也是后续工程化扩展需要继续补强的方向。",
        ],
    )

    replace_section(
        doc,
        "3.3.1 稳定性需求",
        [
            "稳定性需求需要量化表达。结合本地测试结果，本文将系统稳态预测接口的平均响应时间目标设定为不高于 150 ms，P95 响应时间不高于 200 ms；缓存命中请求平均响应时间不高于 30 ms；在 5 并发条件下，预测接口平均响应时间不高于 500 ms，P95 响应时间不高于 600 ms；连续测试过程中接口成功率不低于 99%。对于智能决策模块，要求 AI 接口异常时必须在本地快速返回回退结果，且不能影响预测接口正常工作。",
        ],
    )
    replace_section(
        doc,
        "3.3.2 可维护性需求",
        [
            "可维护性需求强调配置、模块和日志的可追踪性。训练权重必须同时保存对应配置快照，以保证模型参数、数据集和实验设置可回溯；后端接口、常驻推理引擎、前端组件和启动脚本需要分目录组织，避免不同职责代码相互混杂；关键运行状态和异常信息应写入日志，便于后续定位问题。当前项目已经通过 weights 目录中的稳定权重与 JSON 配置快照、engine 与 frontend 的目录划分以及启动日志机制满足这一需求。",
        ],
    )
    replace_section(
        doc,
        "3.3.3 可扩展性需求",
        [
            "可扩展性需求主要体现在两个层面。其一，预测模型与服务层之间应尽量通过统一配置和统一响应结构衔接，使未来替换模型时不必大规模重写前端页面；其二，系统需要预留预测记录、决策记录和服务日志的持久化方案，以支撑后续多用户、多实验或历史回放场景。当前演示版本在接口层已经统一了主要字段结构，但模型枚举仍主动收口到 AGCRN 主线，这种处理保证了论文主线一致，也意味着真正的多模型热切换能力仍有待后续扩展。",
        ],
    )
    replace_section(
        doc,
        "3.3.4 易用性与展示性需求",
        [
            "易用性与展示性需求要求页面能够在有限时间内突出主任务。系统首页应默认呈现关键 KPI、流量预测曲线和参数控制区，用户不需要经过复杂导航即可理解系统核心功能；图例命名、曲线颜色和中文文案必须统一强调“交通流量预测”主线，避免与速度预测等概念混淆；建议区、历史记录和状态标识应尽量直观，便于答辩现场快速说明系统功能。",
        ],
    )
    replace_section(
        doc,
        "3.3.5 兼容性需求",
        [
            "兼容性需求主要包括运行环境兼容与数据接口兼容两部分。前端页面需能够在 Windows 11 本地浏览器环境中稳定运行，并对常见 Chromium 内核浏览器保持一致表现；后端接口应统一输出标准 JSON 结构，便于不同前端组件和后续脚本化测试复用；训练、评估和在线推理阶段应尽量复用统一的数据格式与配置文件，避免因环境不一致导致模型口径变化。",
        ],
    )

    replace_section(
        doc,
        "4.2.1 数据设计概述",
        [
            "系统数据设计可以分为四个层次：第一层是原始交通数据层，主要包括 PEMSD4 的 .geo、.rel 与 .dyna 文件，用于描述节点信息、路网关系和时序流量；第二层是训练与评估缓存层，包括标准化后的 npz 缓存文件、训练导出的权重文件和评估 CSV；第三层是在线推理数据层，负责组织请求参数、场景画像、预测结果、KPI 快照和热力图载荷；第四层是业务持久化设计层，用于记录系统配置、预测历史、决策建议和服务日志。",
            "需要如实说明的是，当前答辩演示版本尚未启用关系数据库，运行时主要依赖本地 JSON、CSV、日志文件和内存缓存完成数据管理。但从系统设计完整性考虑，本文在设计层补充了四类逻辑数据表：system_config（系统配置快照）、prediction_record（预测历史记录）、decision_record（建议结果记录）和 service_log（服务运行日志）。其中，prediction_record 以请求参数、预测摘要、时间戳和模型标识为主键字段组合，decision_record 与 prediction_record 通过 request_id 建立关联，用于后续追溯建议来源。",
            "上述设计使论文不再把“当前演示版本的实现方式”与“系统设计层面的完整数据方案”混为一谈。前者强调现有系统可运行，后者强调若继续工程化扩展，数据应如何持久化与管理，两者在论文中需要明确区分。",
        ],
    )
    replace_section(
        doc,
        "4.2.4 接口数据结构设计",
        [
            "接口数据结构设计直接决定前后端联调效率。预测接口 PredictRequest 的核心字段包括：model_name（字符串，当前固定为 AGCRN）、weights_path（字符串，权重文件路径）、config_json_path（可选字符串，配置快照路径）、generator_params（对象，包含 rainfall_mm、large_event_density、holiday_factor 等场景参数）、traffic_context（对象，包含 congestion_index、avg_speed_kmh、queue_length、intersection_saturation、incident_count、peak_period 等上下文参数）、dataset_name（字符串，默认值为 PEMSD4）、sample_offset（整数）、horizon_steps（可选整数）以及 single_step（布尔值）。",
            "预测接口的返回体至少包含以下字段：prediction_timestamps（未来时间戳数组）、input_window_timestamps（输入窗口时间戳数组）、predictions（预测序列）、actual_series（真实参考序列）、historical_input_series（在线推理输入窗口）、kpi_snapshot（业务指标快照）、spatial_heatmap（节点热力图载荷）、hotspot_labels（热点节点说明）以及 scenario_profile（由场景参数计算得到的归一化场景画像）。此外，接口还会附带 model_metrics，用于展示离线评估得到的平均指标和末步指标，保证前端页面可以同时说明“模型总体能力”和“当前场景结果”。",
            "智能决策接口 LLMDecisionRequest 的输入结构则更聚焦于业务解释层，主要包括 congestion_metrics、predicted_series、horizon_steps 和 include_prompt_preview。其输出包括策略文本、优化系数、是否启用回退模式及原因说明。若结合前述逻辑数据表设计，prediction_record 可以持久化预测接口的输入输出摘要，decision_record 可以持久化建议接口的优化系数与文本结果，从而支撑后续历史查询与实验记录管理。",
        ],
    )

    replace_section(
        doc,
        "4.3.3 参数调节与情景推演功能设计",
        [
            "情景推演模块是本文最容易产生概念误解的部分，因此需要单独澄清。系统并未把降雨量、活动密集度和拥堵状态直接送入 AGCRN 作为训练标签或新增监督特征；相反，这些参数只在在线推理阶段参与场景构造。其作用机制是：先由后端根据场景参数与交通上下文计算场景画像 scenario_profile，再依据场景画像对当前输入窗口进行扰动，最后把扰动后的窗口送入固定权重 AGCRN 模型完成推理。",
            "具体来说，系统首先对 rainfall_mm、large_event_density、holiday_factor、congestion_index、queue_length、intersection_saturation、incident_count 和 avg_speed_kmh 等变量做归一化处理，并构造 pressure_score。其计算形式可以概括为：pressure_score=clip(0.24C+0.20E+0.14R+0.14Q+0.12S+0.10V+0.06I,0,1)，其中 C、E、R、Q、S、V、I 分别表示拥堵、活动、降雨、排队长度、饱和度、速度惩罚和事件数量的归一化结果。该指标用于刻画当前场景相对于默认场景的交通压力程度。",
            "随后，系统根据时间步斜坡 temporal_ramp 和节点敏感度 node_sensitivity 构造在线输入窗口。若原始输入窗口记为 X，则在线窗口 X_online 可表示为 X_online = max(X * multiplier * redistribution, 0)。其中 multiplier 负责把活动密集度、拥堵程度、路口饱和度等因素映射到各时间步和各节点的流量扰动，redistribution 则描述场景变化对节点间流量再分布的影响。也就是说，情景推演结果来源于“场景驱动的输入构造 + AGCRN 固定模型推理”，而不是通过数学上未说明的黑盒方式直接修改模型输出。",
            "基于上述设计，论文能够更准确地界定情景推演模块的边界：该模块适用于比较不同场景下同一路网、同一模型的相对变化趋势，但不能等同于重新训练后的泛化结果，也不能替代真实交通管控后的现场观测数据。",
        ],
    )

    replace_section(
        doc,
        "4.4 系统运行与部署设计",
        [
            "当前系统采用单机部署模式，用于满足论文演示与本地测试需求。部署链路可以概括为：浏览器访问前端页面，前端通过 HTTP 调用 FastAPI 服务，FastAPI 再通过常驻推理引擎调用固定权重 AGCRN 模型完成预测；当用户主动请求智能建议时，后端再按需调用外部大模型接口或本地 mock 容灾逻辑。该模式的优点是部署简单、调试方便、便于答辩现场稳定演示。",
            "但从题目中“基于大数据的系统”这一表述出发，论文需要同时说明该演示部署与未来工程化部署之间的区别。若面向更复杂数据规模和更高并发场景，系统应进一步拆分为前端网关层、预测服务层、决策服务层和持久化存储层，并引入反向代理、异步任务队列、数据库持久化以及容器化部署。预测服务层可继续复用当前 AGCRN 常驻推理引擎，决策服务层则可独立扩展大模型调用与限流策略。",
            "因此，本文将现有部署模式界定为“教学与答辩演示版本的单节点实现”，同时在系统设计中明确给出可扩展方向。这样既能如实反映当前实现边界，也能避免把单机演示误写成已经完成的分布式系统。",
        ],
    )

    replace_section(
        doc,
        "5.2 后端预测接口实现",
        [
            "后端核心文件为 my_traffic_system/api_server.py。该文件通过 FastAPI 定义预测接口与智能决策接口，并负责组织配置快照、模型指标、场景参数和推理结果。预测请求首先由 PredictRequest 模型完成字段校验与默认值填充，避免前端直接把不完整或类型不一致的参数送入推理层。与此同时，后端通过 _load_optional_config_json 和 _flatten_config 两个步骤将权重快照中的模型配置与运行时覆盖参数合并，保证训练阶段与在线阶段使用的关键超参数保持一致。",
            "在返回结果组织上，后端不仅输出预测序列，还同步读取 evaluate_cache 中的评估 CSV，自动整理平均 masked MAE、平均 masked RMSE、平均 R² 等离线指标，并以 model_metrics 字段返回前端。这样做的意义在于把“模型在测试集上的总体表现”和“当前场景的一次预测结果”区分开来，避免页面指标与离线评估指标混用。",
            "接口层还承担基础异常处理与兼容处理。权重路径、配置路径和模型名称会在进入推理逻辑前完成校验；若本地配置文件读取失败，系统会自动回退到环境变量或默认值；若模型指标文件缺失，预测结果仍然可以正常返回，只是前端不展示离线指标。上述处理保证了接口层不会因为非关键附属信息缺失而直接中断主预测链路。",
        ],
    )
    replace_section(
        doc,
        "5.3 在线推理引擎实现",
        [
            "在线推理引擎由 persistent_inference.py 实现，其核心目标是把 AGCRN 模型、标准化器、测试集缓存和节点关系信息在服务启动后一次性加载到内存中，避免每次请求都重新读取权重和数据。引擎初始化阶段会加载数据缓存文件、节点数量、图结构、标准化器以及时间槽信息，并根据邻接矩阵计算节点敏感度 node_sensitivity，为后续情景推演提供节点级扰动依据。",
            "当请求到来时，引擎首先根据 sample_offset 选择测试集样本，再依据场景参数和交通上下文构造 scenario_profile，随后通过 _build_online_window 将原始输入窗口转换为在线场景窗口。模型推理结束后，系统进一步组织历史输入序列、未来真实参考序列、KPI 快照、热点节点列表和空间热力图等结果。由于上述流程全部复用同一个常驻模型实例，因此稳态预测请求可以保持较低延迟。",
            "为了提高重复请求场景下的效率，引擎内部还维护了一个基于请求签名的响应缓存。对相同场景参数和相同样本偏移的重复请求，系统会直接命中缓存并返回 cache_hit=true。测试结果表明，缓存命中请求平均响应时间约为 20.3 ms，这对于前端滑块重复调节和答辩现场多次演示非常有帮助。",
        ],
    )
    replace_section(
        doc,
        "5.5 智能决策功能实现",
        [
            "智能决策接口定义在 api_server.py 的 /api/llm_decision 中。该接口接收当前拥堵指标、预测序列、热点节点信息和时间范围等上下文，随后组织为结构化提示词，要求大模型从交通疏导角度输出策略说明、风险关注点和优化系数。需要强调的是，该接口的职责是解释和辅助比较，而不是替代 AGCRN 完成数值预测；主预测曲线始终由 AGCRN 输出，建议文本与优化系数只是附加决策层信息。",
            "系统对大模型调用设置了两类保护措施。第一，API 密钥通过本地配置文件或环境变量读取，日志中只保留脱敏后的片段；第二，一旦外部接口超时、返回异常或未配置可用提供方，系统会自动切换到本地 mock 建议模式，并在返回结果中明确标识 fallback_reason。这样可以保证“AI 出错不影响主预测链路”的设计目标。",
            "此外，前端展示的绿色优化曲线本质上是基于大模型返回的优化系数对预测序列进行后处理后的策略推演结果，用于帮助用户比较“原始预测”和“建议后趋势”之间的差异。它并不等同于真实交通控制措施实施后的实测流量，因此论文在这里必须避免将其表述为经过现场验证的真实改善效果。",
        ],
    )

    replace_section(
        doc,
        "6.1 测试方法与测试环境",
        [
            "系统测试围绕模型有效性、功能正确性和工程可运行性三个层面展开。模型有效性测试关注 AGCRN 在 PEMSD4 上的离线评估指标与超参数可复现性；功能正确性测试关注预测接口、场景推演、智能决策、可视化展示和容灾逻辑是否满足预期；工程可运行性测试则关注接口响应时间、并发请求表现、缓存命中效果和重复启动稳定性。",
            "测试环境为本地 Windows 11 开发环境，后端依赖 Python 3.10.11、PyTorch 2.6.0、FastAPI 0.135.1 与 Uvicorn 0.42.0，前端依赖 Node.js、React 18.3.1、Vite 6.0.5 与 TypeScript 5.7.2。模型评估权重使用 my_traffic_system/weights/agcrn_pemsd4_latest.m，对应配置快照为 agcrn_pemsd4_latest.json。性能测试通过 FastAPI TestClient 在本地对 /api/predict 和 /api/llm_decision 进行重复调用，统计冷启动、稳态单次请求、缓存命中请求和 5 并发请求的响应时间。",
            "为了保证结果可解释，本文明确区分离线评估指标与在线业务指标。前者来源于 evaluate_cache 中的测试集 CSV，用于说明模型总体预测能力；后者来源于单次预测结果组织出的 kpi_snapshot，用于说明当前场景下的业务含义。该区分有助于避免“把某次场景预测值误写成模型总体精度”的问题。",
        ],
    )
    replace_section(
        doc,
        "6.2.1 模型训练与评估测试",
        [
            "模型训练与评估测试的第一目标是保证实验可复现。根据导出的稳定配置快照，本文主模型使用的关键超参数为：batch_size=64、max_epoch=30、learning_rate=0.003、learner=adam、input_window=12、output_window=12、embed_dim=10、rnn_units=64、num_layers=2、cheb_order=2、train_rate=0.7、eval_rate=0.1、seed=0。上述参数与权重文件一并保存，保证训练设置与在线推理设置可以互相对应。",
            "在 PEMSD4 测试集上，AGCRN 的平均 masked MAE 为 22.318，平均 masked RMSE 为 34.279，平均 masked MAPE 为 16.22%，平均 R² 为 0.9515，平均 EVAR 为 0.9517。为了补充横向对比，本文引入相同数据集与相同输入输出窗口设置下的 GRU 循环网络作为基础深度学习基线。对比结果表明，AGCRN 的平均 masked MAE 从 22.368 降至 22.318，平均 masked RMSE 从 36.166 降至 34.279，平均 R² 从 0.9419 提升至 0.9515，说明在平均意义上，自适应图结构对空间关联建模具有积极作用。",
            "同时也需要客观指出，AGCRN 在末步指标上仍存在误差累积问题。当前末步 masked MAE 为 25.874，末步 masked RMSE 为 39.243，说明随着预测步长增加，模型仍会出现较明显的长时距误差放大现象。因此，本文对 AGCRN 的结论限定为“在当前任务设置下具有较好的平均预测能力”，而不是简单声称其在所有 horizon 上都显著优于循环基线。模型在 PEMSD4 测试集上的主要评价指标如表6- 1所示。",
            "从复现角度看，权重文件、配置快照和评估 CSV 三者可以互相对应，这一点比只在论文中给出若干最终指标更能支撑实验可信度。",
        ],
    )
    replace_section(
        doc,
        "6.2.2 交通流量预测功能测试",
        [
            "交通流量预测功能测试采用默认权重、默认节点与默认样本偏移进行验证。测试输入为固定的权重路径、PEMSD4 数据集名称、12 步预测长度以及一组可解释的交通上下文参数；预期结果是接口返回 prediction_timestamps、predictions、actual_series、historical_input_series、kpi_snapshot 和 spatial_heatmap 等完整字段，且前端能够依据这些字段正确刷新曲线图和指标卡片。",
            "实际测试结果表明，/api/predict 接口能够稳定返回未来 12 个时间步的流量预测序列，同时给出对应的历史输入、真实参考、KPI 快照和热点节点信息。前端主图中的纵轴始终以流量为单位，未再出现“系统标题写流量、曲线实际展示速度”的口径不一致问题，说明主任务定义已在实现层得到落实。",
        ],
    )
    replace_section(
        doc,
        "6.2.3 参数调节与情景推演测试",
        [
            "情景推演测试的目标不是验证模型是否重新训练，而是验证在线场景构造逻辑是否按照论文定义工作。典型测试用例为：保持样本偏移不变，仅提高 rainfall_mm、large_event_density 与 congestion_index，并检查 scenario_profile 中的 pressure_score 是否同步升高，预测曲线和 KPI 是否发生对应变化。预期结果是同一测试样本在不同场景画像下输出不同的相对趋势，而不是简单返回相同结果。",
            "实际测试表明，参数变化后系统会重新构造在线输入窗口并执行推理，前端曲线与 KPI 可同步刷新。由于场景参数是通过启发式权重进入在线窗口构造，而不是进入训练过程，因此本文把该模块界定为“在线场景推演”而非“重新训练后的泛化测试”。这种表述更符合当前实现逻辑，也避免了论文中的概念外延过大。",
        ],
    )
    replace_section(
        doc,
        "6.2.4 智能决策功能测试",
        [
            "智能决策功能测试分为在线提供方可用和本地容灾回退两类场景。在线模式下，用户手动点击“生成 AI 建议”按钮，接口根据拥堵指标与预测序列返回策略文本、优化系数与结构化说明，前端随后绘制绿色策略推演曲线；预期结果是建议文本、状态标识和历史记录能够正常展示。",
            "容灾模式测试通过启用本地 mock 或故意制造无效外部配置触发。测试结果表明，当真实大模型接口不可用时，系统不会清空既有预测结果，而是返回本地生成的回退建议，并在前端明确显示容灾状态。这说明智能决策模块已经满足“辅助链路失败不拖垮主预测链路”的基本要求。",
        ],
    )
    replace_section(
        doc,
        "6.2.5 可视化展示功能测试",
        [
            "可视化展示测试主要检查页面结构、图例口径、中文文案一致性以及图表交互后的联动效果。测试用例包括：默认场景页面加载、调整参数后主图与 KPI 是否同步刷新、未生成建议时绿色优化曲线是否隐藏、生成建议后历史记录是否可以滚动查看。预期结果是页面应围绕“交通流量预测”主线稳定展示，不出现概念混乱或图例误标。",
            "实际测试中，当前版本页面能够稳定展示历史观测、基准预测与策略推演三类信息，左侧控制区与建议区布局清晰，历史记录也能够持续保留。页面结构较好地支撑了论文中的功能说明。",
        ],
    )
    replace_section(
        doc,
        "6.2.6 稳定性与容错测试",
        [
            "稳定性与容错测试关注重复启动、缓存命中、并发请求和外部依赖异常四类场景。重复启动测试要求前后端服务多次拉起后仍能正常访问；缓存命中测试要求对完全相同的预测请求返回 cache_hit=true；并发测试采用 5 个并发工作线程发送 10 次预测请求；外部依赖异常测试要求 AI 接口失败时回退到本地 mock 结果。",
            "本地性能测试结果显示：系统冷启动后首次预测请求耗时约 9919.996 ms，主要成本来自常驻推理引擎初始化；在模型已加载的稳态条件下，单次预测请求平均响应时间约为 110.948 ms，P95 约为 120.338 ms；缓存命中请求平均响应时间约为 20.324 ms，P95 约为 20.986 ms；5 并发条件下预测请求平均响应时间约为 416.946 ms，P95 约为 525.880 ms。上述结果满足前文提出的非功能需求阈值。",
            "结合多次重启测试、AI 回退测试和缓存测试，可以认为系统已经具备较好的本地演示稳定性。综合各模块测试情况，系统主要功能与性能测试结果汇总如表6- 2所示。",
        ],
    )
    replace_section(
        doc,
        "6.3 测试结果分析",
        [
            "从模型结果看，AGCRN 在平均指标上优于基础 GRU 基线，尤其在平均 masked RMSE 和平均 R² 上表现更稳定，这说明引入自适应图结构确实增强了模型对路网空间关联的利用能力。但同时，AGCRN 在末步指标上仍存在误差累积，这意味着模型在长时距预测上的稳定性仍有提升空间。因此，本文对模型效果的判断保持在“当前任务设置下具有较好平均性能”的范围内，而不作过度推广。",
            "从系统工程性看，常驻推理引擎、响应缓存和接口分层设计显著改善了在线服务体验。冷启动虽然需要约 9.9 s 完成模型加载，但启动完成后稳态预测平均响应时间维持在 111 ms 左右，缓存命中请求约为 20 ms，5 并发条件下也能控制在 0.6 s 以内，说明系统已经具备软件工程毕业设计所要求的基本可运行性与可展示性。",
            "从论文严谨性看，本次测试还帮助厘清了两个边界。第一，情景推演模块依赖在线场景构造与固定模型推理，其结论应理解为相对趋势比较，而非重新训练后的泛化结论；第二，智能决策曲线属于策略推演结果，而非真实管控措施实施后的观测结果。明确这些边界有助于保证论文表述与实际系统能力保持一致。",
        ],
    )

    replace_section(
        doc,
        "7.1 总结",
        [
            "本文围绕城市交通流量预测这一主任务，完成了一套基于 PEMSD4 与 AGCRN 的系统设计与实现。与只停留在离线模型训练的实现方式不同，本文把模型训练、权重导出、常驻推理、接口服务、前端可视化和智能决策组织为统一链路，使交通流量预测能力能够以可交互系统形式被调用和展示。",
            "在模型层面，本文给出了可复现实验设置，并明确说明了 AGCRN 的输入输出维度、核心超参数以及与在线场景推演模块之间的真实关系。测试结果表明，AGCRN 在 PEMSD4 上取得了较好的平均预测指标，并在平均误差与平均拟合度上优于基础 GRU 基线。与此同时，论文也客观指出了模型在长时距预测上的误差累积问题，避免对模型能力作超出事实的扩展性表述。",
            "在系统层面，本文通过 FastAPI、React 与常驻推理引擎构建了可稳定运行的交通流量预测系统，并通过性能测试、缓存测试、并发测试和容灾测试验证了系统的工程可运行性。总体而言，本文完成的是一个围绕交通流量预测主线、兼顾模型理解与软件实现的本科毕业设计系统。",
        ],
    )

    table3_rows = [
        ["指标名称", "数值"],
        ["平均 masked MAE", "22.318"],
        ["平均 masked RMSE", "34.279"],
        ["平均 masked MAPE", "16.22%"],
        ["平均 R²", "0.9515"],
        ["平均 EVAR", "0.9517"],
        ["末步 masked MAE", "25.874"],
        ["末步 masked RMSE", "39.243"],
        ["末步 R²", "0.9369"],
        ["GRU 平均 masked MAE", "22.368"],
        ["GRU 平均 masked RMSE", "36.166"],
        ["GRU 平均 R²", "0.9419"],
    ]
    update_table_rows(doc.tables[2], table3_rows)

    table4_rows = [
        ["测试模块", "主要检查内容", "测试结果"],
        ["模型训练与评估", "超参数快照、权重加载、AGCRN 与 GRU 指标对比", "通过"],
        ["交通流量预测", "/api/predict 返回 12 步预测序列、参考序列、KPI 与热力图", "通过"],
        ["情景推演", "参数变化后 pressure_score、曲线与 KPI 同步变化", "通过"],
        ["智能决策", "建议文本、优化系数、历史记录与状态标识正确返回", "通过"],
        ["容灾机制", "AI 接口失败后回退本地建议且不影响预测链路", "通过"],
        ["缓存命中", "重复请求返回 cache_hit=true，平均响应时间约 20.3 ms", "通过"],
        ["并发性能", "5 并发 10 次请求平均 416.9 ms，P95 525.9 ms", "通过"],
        ["页面展示", "主图、KPI、建议区与中文文案口径一致", "通过"],
    ]
    update_table_rows(doc.tables[3], table4_rows)

    doc.save(OUTPUT_DOCX)
    print(str(OUTPUT_DOCX))


if __name__ == "__main__":
    main()
