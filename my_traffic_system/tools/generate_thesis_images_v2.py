from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps


REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEM_ROOT = REPO_ROOT / "my_traffic_system"
LOG_ROOT = SYSTEM_ROOT / "logs"
OUTPUT_DIR = Path(r"C:\Users\27336\Desktop\毕设\图片")

MAIN_UI_PATH = LOG_ROOT / "frontend_latest_overview.png"

BG = "#FFFFFF"
TEXT = "#262A2F"
TEXT_SOFT = "#70757D"
BORDER = "#C8CDD4"
BOX_FILL = "#F5F6F8"
PANEL_BORDER = "#D4D8DE"
ARROW = "#8C9199"


FONT_CANDIDATES = [
    ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
    ("C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simhei.ttf"),
    ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simhei.ttf"),
]


def pick_font_path(bold: bool) -> str:
    for regular_path, bold_path in FONT_CANDIDATES:
        chosen = bold_path if bold else regular_path
        if Path(chosen).exists():
            return chosen
    return "arial.ttf"


def get_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(pick_font_path(bold), size=size)
    except OSError:
        return ImageFont.load_default()


FONT_PANEL = get_font(26, bold=True)
FONT_BOX = get_font(28, bold=True)
FONT_BODY = get_font(22)
FONT_SMALL = get_font(18)


def create_canvas(width: int, height: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (width, height), BG)
    return image, ImageDraw.Draw(image)


def multiline_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, *, spacing: int = 8) -> tuple[int, int]:
    left, top, right, bottom = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align="center")
    return right - left, bottom - top


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> str:
    if "\n" in text:
        return "\n".join(wrap_text(draw, line, font, max_width) for line in text.split("\n"))

    current = ""
    lines: list[str] = []
    for char in text:
        candidate = current + char
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = char
    if current:
        lines.append(current)
    return "\n".join(lines)


def draw_panel(draw: ImageDraw.ImageDraw, rect: Sequence[int], label: str) -> None:
    x1, y1, x2, y2 = rect
    draw.rounded_rectangle(rect, radius=10, outline=PANEL_BORDER, width=2)
    label_w, label_h = multiline_size(draw, label, FONT_PANEL, spacing=4)
    label_left = x1 + (x2 - x1 - label_w - 30) / 2
    label_rect = (label_left, y1 - 18, label_left + label_w + 30, y1 + 18)
    draw.rectangle(label_rect, fill=BG)
    draw.text((label_left + 15, y1 - 11), label, fill=TEXT_SOFT, font=FONT_PANEL)


def draw_box(
    draw: ImageDraw.ImageDraw,
    rect: Sequence[int],
    text: str,
    *,
    font: ImageFont.ImageFont = FONT_BOX,
    fill: str = BOX_FILL,
    outline: str = BORDER,
    radius: int = 8,
    padding: int = 18,
) -> None:
    draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=2)
    x1, y1, x2, y2 = rect
    wrapped = wrap_text(draw, text, font, max_width=(x2 - x1) - padding * 2)
    text_w, text_h = multiline_size(draw, wrapped, font)
    draw.multiline_text(
        (x1 + (x2 - x1 - text_w) / 2, y1 + (y2 - y1 - text_h) / 2),
        wrapped,
        fill=TEXT,
        font=font,
        align="center",
        spacing=8,
    )


def draw_note(draw: ImageDraw.ImageDraw, rect: Sequence[int], text: str) -> None:
    draw_box(draw, rect, text, font=FONT_BODY, fill="#FAFBFC", outline=PANEL_BORDER, radius=8, padding=20)


def top_center(rect: Sequence[int]) -> tuple[int, int]:
    x1, y1, x2, _ = rect
    return ((x1 + x2) // 2, y1)


def bottom_center(rect: Sequence[int]) -> tuple[int, int]:
    x1, _, x2, y2 = rect
    return ((x1 + x2) // 2, y2)


def left_center(rect: Sequence[int]) -> tuple[int, int]:
    x1, y1, _, y2 = rect
    return (x1, (y1 + y2) // 2)


def right_center(rect: Sequence[int]) -> tuple[int, int]:
    _, y1, x2, y2 = rect
    return (x2, (y1 + y2) // 2)


def draw_arrow(draw: ImageDraw.ImageDraw, points: Sequence[tuple[int, int]], *, color: str = ARROW, width: int = 3) -> None:
    if len(points) < 2:
        return
    draw.line(points, fill=color, width=width)
    end = points[-1]
    prev = points[-2]
    if end[0] == prev[0]:
        if end[1] >= prev[1]:
            head = [(end[0], end[1]), (end[0] - 8, end[1] - 14), (end[0] + 8, end[1] - 14)]
        else:
            head = [(end[0], end[1]), (end[0] - 8, end[1] + 14), (end[0] + 8, end[1] + 14)]
    else:
        if end[0] >= prev[0]:
            head = [(end[0], end[1]), (end[0] - 14, end[1] - 8), (end[0] - 14, end[1] + 8)]
        else:
            head = [(end[0], end[1]), (end[0] + 14, end[1] - 8), (end[0] + 14, end[1] + 8)]
    draw.polygon(head, fill=color)


def draw_diamond(draw: ImageDraw.ImageDraw, rect: Sequence[int], text: str) -> None:
    x1, y1, x2, y2 = rect
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    points = [(cx, y1), (x2, cy), (cx, y2), (x1, cy)]
    draw.polygon(points, fill=BG, outline=BORDER)
    wrapped = wrap_text(draw, text, FONT_BODY, max_width=(x2 - x1) - 40)
    text_w, text_h = multiline_size(draw, wrapped, FONT_BODY)
    draw.multiline_text((cx - text_w / 2, cy - text_h / 2), wrapped, font=FONT_BODY, fill=TEXT, align="center", spacing=8)


def save_png(image: Image.Image, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_DIR / filename
    image.save(target, dpi=(300, 300))
    print(f"Saved: {target}")


def auto_crop(image: Image.Image, *, padding: int = 28) -> Image.Image:
    rgb = image.convert("RGB")
    background = Image.new("RGB", rgb.size, BG)
    diff = ImageChops.difference(rgb, background).convert("L")
    bbox = diff.point(lambda value: 255 if value > 8 else 0).getbbox()
    if bbox is None:
        return image
    x1, y1, x2, y2 = bbox
    return image.crop((max(0, x1 - padding), max(0, y1 - padding), min(image.width, x2 + padding), min(image.height, y2 + padding)))


def framed_image(image: Image.Image, *, border: int = 24) -> Image.Image:
    return ImageOps.expand(image.convert("RGB"), border=border, fill=BG)


def export_main_ui() -> None:
    ui = Image.open(MAIN_UI_PATH).convert("RGB")
    ui = auto_crop(ui, padding=40)
    ratio = 2400 / ui.width
    ui = ui.resize((2400, int(ui.height * ratio)), Image.Resampling.LANCZOS)
    ui = ImageOps.expand(ui, border=24, fill=BG)
    framed = Image.new("RGB", (ui.width + 40, ui.height + 40), BG)
    draw = ImageDraw.Draw(framed)
    outer = (20, 20, framed.width - 20, framed.height - 20)
    draw.rounded_rectangle(outer, radius=10, outline=PANEL_BORDER, width=2)
    framed.paste(ui, (20, 20))
    save_png(framed, "图5.4 系统主界面.png")


def export_decision_panel() -> None:
    image, draw = create_canvas(1400, 1680)
    outer = (70, 60, 1330, 1600)
    draw.rounded_rectangle(outer, radius=12, outline=PANEL_BORDER, width=2)

    draw.text((140, 130), "决策输出", font=FONT_SMALL, fill=TEXT_SOFT)
    draw.text((140, 175), "交通疏导建议", font=FONT_BOX, fill=TEXT)

    button = (140, 260, 340, 330)
    badge = (380, 260, 570, 330)
    draw.rounded_rectangle(button, radius=28, outline=BORDER, width=2, fill=BG)
    draw.rounded_rectangle(badge, radius=28, outline=BORDER, width=2, fill=BOX_FILL)
    bw, bh = multiline_size(draw, "生成AI建议", FONT_BODY)
    draw.text((button[0] + (button[2] - button[0] - bw) / 2, button[1] + (button[3] - button[1] - bh) / 2), "生成AI建议", font=FONT_BODY, fill=TEXT)
    draw.ellipse((405, 282, 425, 302), fill=TEXT_SOFT)
    sw, sh = multiline_size(draw, "AI 在线决策", FONT_BODY)
    draw.text((438, badge[1] + (badge[3] - badge[1] - sh) / 2), "AI 在线决策", font=FONT_BODY, fill=TEXT)

    suggestion = (140, 390, 1210, 700)
    draw_note(
        draw,
        suggestion,
        "【响应级别】yellow\n【总体策略】建议优先优化主干道相位差，\n对核心拥堵走廊实施分流，并同步发布绕行提示。\n【调度动作】强化主路信号绿波；对热点路口加派引导；\n对大型活动周边进行提前分流。\n【优化系数】0.92 → 0.88 → 0.85 → 0.87",
    )

    draw.text((140, 790), "历史决策记录", font=FONT_BOX, fill=TEXT)

    card1 = (140, 860, 1210, 1085)
    card2 = (140, 1130, 1210, 1355)
    draw_note(draw, card1, "建议先保障主干走廊连续通行，再逐步向次干路释放车流。")
    draw_note(draw, card2, "建议在晚高峰阶段缩短信号周期波动幅度，并提高公交优先权重。")
    draw.text((170, 885), "最新结果", font=FONT_SMALL, fill=TEXT_SOFT)
    t1w, _ = multiline_size(draw, "16:29:41", FONT_SMALL)
    draw.text((1180 - t1w, 885), "16:29:41", font=FONT_SMALL, fill=TEXT_SOFT)
    draw.text((170, 1155), "历史记录 1", font=FONT_SMALL, fill=TEXT_SOFT)
    t2w, _ = multiline_size(draw, "16:18:07", FONT_SMALL)
    draw.text((1180 - t2w, 1155), "16:18:07", font=FONT_SMALL, fill=TEXT_SOFT)

    tag1 = (170, 1028, 275, 1060)
    tag2 = (170, 1298, 275, 1330)
    draw.rounded_rectangle(tag1, radius=14, outline=BORDER, width=2, fill=BG)
    draw.rounded_rectangle(tag2, radius=14, outline=BORDER, width=2, fill=BG)
    tag1w, tag1h = multiline_size(draw, "在线结果", FONT_SMALL)
    tag2w, tag2h = multiline_size(draw, "历史记录", FONT_SMALL)
    draw.text((tag1[0] + (tag1[2] - tag1[0] - tag1w) / 2, tag1[1] + (tag1[3] - tag1[1] - tag1h) / 2), "在线结果", font=FONT_SMALL, fill=TEXT_SOFT)
    draw.text((tag2[0] + (tag2[2] - tag2[0] - tag2w) / 2, tag2[1] + (tag2[3] - tag2[1] - tag2h) / 2), "历史记录", font=FONT_SMALL, fill=TEXT_SOFT)
    save_png(image, "图5.5 智能决策与历史记录区域.png")


def figure_3_1() -> None:
    image, draw = create_canvas(3000, 1300)

    predict_panel = (70, 80, 2930, 500)
    decision_panel = (1680, 620, 2930, 1210)
    draw_panel(draw, predict_panel, "预测主链路")
    draw_panel(draw, decision_panel, "建议链路")

    b1 = (150, 210, 500, 320)
    b2 = (620, 210, 970, 320)
    b3 = (1090, 210, 1440, 320)
    b4 = (1560, 210, 1910, 320)
    b5 = (2030, 210, 2380, 320)
    b6 = (2500, 210, 2850, 320)
    boxes = [
        (b1, "启动系统并进入前端页面"),
        (b2, "加载默认场景\n展示初始预测结果"),
        (b3, "用户调整降雨量、活动密集度\n拥堵状态与高峰时段"),
        (b4, "前端调用\n/api/predict"),
        (b5, "常驻推理引擎构造在线窗口\n并执行 AGCRN 预测"),
        (b6, "返回历史观测、预测结果\n与 KPI 并刷新页面"),
    ]
    for rect, text in boxes:
        draw_box(draw, rect, text)

    d1 = (1850, 760, 2760, 860)
    d2 = (1850, 915, 2760, 1015)
    d3 = (1850, 1070, 2760, 1170)
    for rect, text in [
        (d1, "用户手动点击“生成 AI 建议”"),
        (d2, "前端调用 /api/llm_decision\n组织拥堵指标与预测结果"),
        (d3, "返回建议文本、优化系数\n更新绿色优化曲线与历史记录"),
    ]:
        draw_box(draw, rect, text)

    draw_arrow(draw, [right_center(b1), left_center(b2)])
    draw_arrow(draw, [right_center(b2), left_center(b3)])
    draw_arrow(draw, [right_center(b3), left_center(b4)])
    draw_arrow(draw, [right_center(b4), left_center(b5)])
    draw_arrow(draw, [right_center(b5), left_center(b6)])
    x6, y6 = bottom_center(b6)
    draw_arrow(draw, [(x6, y6), (x6, 690), (2305, 690), top_center(d1)])
    draw_arrow(draw, [bottom_center(d1), top_center(d2)])
    draw_arrow(draw, [bottom_center(d2), top_center(d3)])

    note = (120, 640, 1490, 980)
    draw_panel(draw, note, "流程约束")
    draw_note(
        draw,
        (170, 730, 1440, 900),
        "系统先完成交通流量预测，再由用户决定是否触发智能建议。\nAI 模块负责解释与推演，不替代 AGCRN 的数值预测职责。",
    )
    save_png(image, "图3.1 系统业务流程图.png")


def figure_4_1() -> None:
    image, draw = create_canvas(3300, 1450)

    data_panel = (70, 170, 700, 650)
    engine_panel = (820, 170, 1370, 850)
    model_panel = (1490, 170, 2040, 850)
    service_panel = (2160, 170, 2720, 1020)
    display_panel = (2830, 80, 3210, 1020)

    draw_panel(draw, data_panel, "数据层")
    draw_panel(draw, engine_panel, "引擎层")
    draw_panel(draw, model_panel, "模型层")
    draw_panel(draw, service_panel, "服务层")
    draw_panel(draw, display_panel, "展示层")

    raw = (140, 260, 620, 340)
    gen = (140, 390, 620, 470)
    files = (140, 520, 620, 600)
    for rect, text in [
        (raw, "PEMSD4 原始数据集"),
        (gen, "TrafficGenerator 模拟场景数据"),
        (files, "标准数据文件\n.geo / .rel / .dyna / .json"),
    ]:
        draw_box(draw, rect, text)

    adapter = (900, 260, 1290, 340)
    backend = (900, 390, 1290, 470)
    cache = (900, 620, 1290, 700)
    for rect, text in [
        (adapter, "framework_adapter.py"),
        (backend, "training_backend.py"),
        (cache, "runtime_cache 评估缓存"),
    ]:
        draw_box(draw, rect, text)

    trainer = (1570, 330, 1960, 410)
    weights = (1570, 510, 1960, 610)
    for rect, text in [
        (trainer, "AGCRN 训练脚本"),
        (weights, "稳定权重与配置快照\nagcrn_pemsd4_latest.m/.json"),
    ]:
        draw_box(draw, rect, text)

    engine = (2240, 260, 2640, 340)
    predict = (2240, 430, 2640, 510)
    decision = (2240, 600, 2640, 680)
    storage = (2240, 780, 2640, 900)
    for rect, text in [
        (engine, "PersistentInference\nEngine"),
        (predict, "FastAPI /api/predict"),
        (decision, "FastAPI /api/llm_decision"),
        (storage, "persistence.py + SQLite\nprediction / decision / log"),
    ]:
        draw_box(draw, rect, text)

    front = (2890, 150, 3150, 230)
    kpi = (2890, 350, 3150, 430)
    curve = (2890, 520, 3150, 620)
    ai = (2890, 740, 3150, 820)
    for rect, text in [
        (front, "React + Vite 前端"),
        (kpi, "KPI 面板"),
        (curve, "流量预测曲线"),
        (ai, "建议面板与历史记录"),
    ]:
        draw_box(draw, rect, text)

    draw_arrow(draw, [right_center(raw), (670, right_center(raw)[1]), (670, left_center(files)[1]), left_center(files)])
    draw_arrow(draw, [right_center(gen), (670, right_center(gen)[1]), (670, left_center(files)[1]), left_center(files)])
    draw_arrow(draw, [right_center(files), (760, right_center(files)[1]), left_center(adapter)])
    draw_arrow(draw, [bottom_center(adapter), top_center(backend)])
    draw_arrow(draw, [right_center(backend), left_center(trainer)])
    draw_arrow(draw, [bottom_center(trainer), top_center(weights)])
    draw_arrow(draw, [right_center(weights), left_center(engine)])
    draw_arrow(draw, [bottom_center(engine), top_center(predict)])
    draw_arrow(draw, [bottom_center(front), (3020, 300), (2440, 300), top_center(predict)])
    draw_arrow(draw, [bottom_center(front), (3020, 560), (2440, 560), top_center(decision)])
    draw_arrow(draw, [right_center(predict), left_center(kpi)])
    draw_arrow(draw, [right_center(predict), (2810, right_center(predict)[1]), (2810, left_center(curve)[1]), left_center(curve)])
    draw_arrow(draw, [right_center(decision), (2810, right_center(decision)[1]), (2810, left_center(ai)[1]), left_center(ai)])
    draw_arrow(draw, [right_center(decision), (2810, right_center(decision)[1]), (2810, 585), left_center(curve)])
    draw_arrow(draw, [bottom_center(predict), top_center(storage)])
    draw_arrow(draw, [bottom_center(decision), top_center(storage)])
    draw_arrow(draw, [bottom_center(cache), (1095, 760), (2240, 760), left_center(storage)])
    save_png(image, "图4.1 系统总体架构图.png")


def table_box(draw: ImageDraw.ImageDraw, rect: Sequence[int], title: str, fields: Iterable[str]) -> None:
    x1, y1, x2, y2 = rect
    draw.rounded_rectangle(rect, radius=8, fill=BG, outline=BORDER, width=2)
    header = (x1, y1, x2, y1 + 70)
    draw.rectangle(header, fill=BOX_FILL, outline=BORDER, width=2)
    tw, th = multiline_size(draw, title, FONT_BOX)
    draw.text((x1 + (x2 - x1 - tw) / 2, y1 + (70 - th) / 2), title, font=FONT_BOX, fill=TEXT)
    bullet = "\n".join(f"• {item}" for item in fields)
    wrapped = wrap_text(draw, bullet, FONT_BODY, max_width=(x2 - x1) - 36)
    draw.multiline_text((x1 + 18, y1 + 95), wrapped, font=FONT_BODY, fill=TEXT, spacing=10)


def figure_4_2() -> None:
    image, draw = create_canvas(3200, 1600)

    source_panel = (70, 170, 980, 710)
    api_panel = (1110, 170, 2020, 710)
    sqlite_panel = (2150, 90, 3120, 1490)
    draw_panel(draw, source_panel, "数据与业务来源")
    draw_panel(draw, api_panel, "接口结构")
    draw_panel(draw, sqlite_panel, "SQLite 持久化")

    s1 = (150, 260, 900, 350)
    s2 = (150, 400, 900, 490)
    s3 = (150, 540, 900, 630)
    for rect, text in [
        (s1, "PEMSD4 原始数据与训练缓存"),
        (s2, "稳定权重、配置快照与评估 CSV"),
        (s3, "预测结果、建议结果与服务事件来源"),
    ]:
        draw_box(draw, rect, text)

    a1 = (1190, 250, 1940, 380)
    a2 = (1190, 430, 1940, 560)
    a3 = (1190, 610, 1940, 680)
    for rect, text in [
        (a1, "PredictRequest / PredictResponse\nweights_path、dataset_name、generator_params、traffic_context\npredictions、kpi_snapshot、model_metrics、prediction_record_id"),
        (a2, "LLMDecisionRequest / LLMDecisionResponse\ncongestion_metrics、predicted_series、horizon_steps\nstrategy_text、optimized_adjustments、decision_record_id"),
        (a3, "持久化告警与服务事件"),
    ]:
        draw_note(draw, rect, text)

    db_file = (2240, 180, 3030, 250)
    schema = (2240, 290, 3030, 360)
    draw_box(draw, db_file, "traffic_system.db", font=FONT_BODY)
    draw_box(draw, schema, "traffic_system_schema.sql", font=FONT_BODY)

    t1 = (2240, 430, 3030, 760)
    t2 = (2240, 830, 3030, 1180)
    t3 = (2240, 1250, 3030, 1440)
    table_box(
        draw,
        t1,
        "prediction_record",
        [
            "record_id、created_at",
            "model_name、dataset_name",
            "sample_offset、horizon_steps、cache_hit",
            "request_payload、response_summary",
            "索引：idx_prediction_model_time",
        ],
    )
    table_box(
        draw,
        t2,
        "decision_record",
        [
            "record_id、created_at",
            "llm_provider、llm_model、is_fallback",
            "request_payload、strategy_text",
            "optimized_adjustments、response_summary",
            "索引：idx_decision_provider_time",
        ],
    )
    table_box(
        draw,
        t3,
        "service_log",
        [
            "id、created_at",
            "event_type、level、detail",
            "索引：idx_service_log_event_time",
        ],
    )

    draw_arrow(draw, [right_center(s1), left_center(a1)])
    draw_arrow(draw, [right_center(s2), left_center(a1)])
    draw_arrow(draw, [right_center(s3), left_center(a2)])
    draw_arrow(draw, [bottom_center(db_file), top_center(t1)])
    draw_arrow(draw, [bottom_center(schema), (2635, 400), top_center(t2)])
    draw_arrow(draw, [right_center(a1), left_center(t1)])
    draw_arrow(draw, [right_center(a2), left_center(t2)])
    draw_arrow(draw, [right_center(a3), left_center(t3)])
    save_png(image, "图4.2 系统数据存储与SQLite表结构图.png")


def figure_4_3() -> None:
    image, draw = create_canvas(3000, 1450)

    left_panel = (70, 170, 920, 980)
    center_panel = (1060, 330, 1940, 860)
    right_panel = (2080, 170, 2930, 980)
    bottom_panel = (1060, 1060, 1940, 1330)
    draw_panel(draw, left_panel, "支撑模块")
    draw_panel(draw, center_panel, "核心模块")
    draw_panel(draw, right_panel, "前端与决策模块")
    draw_panel(draw, bottom_panel, "持久化模块")

    lg = (170, 280, 820, 380)
    lt = (170, 470, 820, 570)
    lo = (170, 660, 820, 760)
    cc = (1200, 510, 1800, 670)
    rf = (2190, 280, 2820, 380)
    rd = (2190, 560, 2820, 660)
    bp = (1180, 1160, 1820, 1240)
    for rect, text in [
        (lg, "数据生成模块\nTrafficGenerator"),
        (lt, "模型训练模块\ntrain_flow_model.py / training_backend.py"),
        (lo, "启停与部署模块\nstart/stop / Docker / nginx"),
        (cc, "在线推理模块\nPersistentInference\nEngine\nAGCRN + 场景窗口构造"),
        (rf, "前端可视化模块\nApp / TrafficDashboard\nKPI + 曲线 + 控制面板"),
        (rd, "智能决策模块\n/api/llm_decision\n建议文本与优化曲线"),
        (bp, "SQLite 持久化模块\nprediction_record / decision_record\n/ service_log"),
    ]:
        draw_box(draw, rect, text)

    draw_arrow(draw, [right_center(lg), left_center(cc)])
    draw_arrow(draw, [right_center(lt), left_center(cc)])
    draw_arrow(draw, [right_center(lo), (980, right_center(lo)[1]), (980, left_center(cc)[1]), left_center(cc)])
    draw_arrow(draw, [right_center(lo), (980, right_center(lo)[1]), (980, left_center(rf)[1]), left_center(rf)])
    draw_arrow(draw, [right_center(cc), left_center(rf)])
    draw_arrow(draw, [right_center(rf), left_center(rd)])
    draw_arrow(draw, [left_center(rd), (1960, left_center(rd)[1]), (1960, 590), right_center(cc)])
    draw_arrow(draw, [bottom_center(cc), top_center(bp)])
    draw_arrow(draw, [bottom_center(rd), (2505, 1130), right_center(bp)])
    save_png(image, "图4.3 系统功能模块关系图.png")


def figure_5_1() -> None:
    image, draw = create_canvas(2400, 1800)

    b1 = (700, 120, 1700, 220)
    b2 = (700, 310, 1700, 410)
    b3 = (700, 500, 1700, 600)
    b4 = (700, 690, 1700, 790)
    b5 = (700, 880, 1700, 980)
    o1 = (170, 1120, 770, 1240)
    o2 = (900, 1120, 1500, 1240)
    o3 = (1630, 1120, 2230, 1240)
    b6 = (700, 1450, 1700, 1550)

    for rect, text in [
        (b1, "准备 PEMSD4 数据集与配置"),
        (b2, "执行 train_flow_model.py\n固定模型为 AGCRN，数据集为 PEMSD4"),
        (b3, "进入 training_backend.py\n加载模型、执行器与训练环境"),
        (b4, "完成训练、验证与测试\n生成 evaluate_cache 评估结果"),
        (b5, "导出稳定权重与配置快照"),
        (o1, "agcrn_pemsd4_latest.m\n稳定权重"),
        (o2, "agcrn_pemsd4_latest.json\n配置快照"),
        (o3, "runtime_cache\n评估 CSV"),
        (b6, "供 /api/predict 与常驻推理引擎稳定加载"),
    ]:
        draw_box(draw, rect, text)

    draw_arrow(draw, [bottom_center(b1), top_center(b2)])
    draw_arrow(draw, [bottom_center(b2), top_center(b3)])
    draw_arrow(draw, [bottom_center(b3), top_center(b4)])
    draw_arrow(draw, [bottom_center(b4), top_center(b5)])
    draw_arrow(draw, [bottom_center(b5), (970, 1060), top_center(o1)])
    draw_arrow(draw, [bottom_center(b5), top_center(o2)])
    draw_arrow(draw, [bottom_center(b5), (1930, 1060), top_center(o3)])
    draw_arrow(draw, [bottom_center(o1), (470, 1350), (1200, 1350), top_center(b6)])
    draw_arrow(draw, [bottom_center(o2), (1200, 1350), top_center(b6)])
    draw_arrow(draw, [bottom_center(o3), (1930, 1350), (1200, 1350), top_center(b6)])
    save_png(image, "图5.1 模型训练与权重导出流程图.png")


def figure_5_2() -> None:
    image, draw = create_canvas(2500, 1900)

    b1 = (760, 100, 1740, 200)
    b2 = (760, 270, 1740, 370)
    b3 = (760, 440, 1740, 540)
    b4 = (760, 610, 1740, 730)
    d1 = (980, 820, 1520, 980)
    h1 = (220, 1120, 900, 1220)
    m1 = (1200, 1080, 2060, 1180)
    m2 = (1200, 1250, 2060, 1350)
    m3 = (1200, 1420, 2060, 1520)
    end = (760, 1700, 1740, 1800)

    for rect, text in [
        (b1, "前端发起 /api/predict 请求"),
        (b2, "FastAPI + Pydantic 校验参数\n合并 config_json_path 与 runtime_overrides"),
        (b3, "ENGINE_MANAGER 获取常驻引擎\n定位固定权重与 PEMSD4 数据集"),
        (b4, "选择 sample_offset\n构造 scenario_profile 与 online_window"),
        (h1, "直接返回缓存结果\ncache_hit = true"),
        (m1, "未命中缓存时继续执行 AGCRN.predict"),
        (m2, "组织 historical_input_series、actual_series\nkpi_snapshot、hotspot_labels、spatial_heatmap"),
        (m3, "写入缓存与 prediction_record\n返回 prediction_record_id"),
        (end, "前端刷新 KPI、模型评估指标与预测曲线"),
    ]:
        draw_box(draw, rect, text)
    draw_diamond(draw, d1, "是否命中场景缓存？")

    draw_arrow(draw, [bottom_center(b1), top_center(b2)])
    draw_arrow(draw, [bottom_center(b2), top_center(b3)])
    draw_arrow(draw, [bottom_center(b3), top_center(b4)])
    draw_arrow(draw, [bottom_center(b4), top_center(d1)])
    draw_arrow(draw, [left_center(d1), (760, left_center(d1)[1]), (760, 1170), right_center(h1)])
    draw_arrow(draw, [bottom_center(d1), top_center(m1)])
    draw_arrow(draw, [bottom_center(m1), top_center(m2)])
    draw_arrow(draw, [bottom_center(m2), top_center(m3)])
    draw_arrow(draw, [bottom_center(h1), (560, 1600), (1250, 1600), top_center(end)])
    draw_arrow(draw, [bottom_center(m3), top_center(end)])
    save_png(image, "图5.2 在线预测处理流程图.png")


def figure_5_3() -> None:
    image, draw = create_canvas(2500, 1950)

    b1 = (760, 100, 1740, 200)
    b2 = (760, 270, 1740, 370)
    b3 = (760, 440, 1740, 540)
    b4 = (760, 610, 1740, 710)
    d1 = (980, 800, 1520, 960)
    n1 = (230, 1110, 910, 1210)
    y1 = (1590, 1110, 2270, 1210)
    m1 = (760, 1390, 1740, 1490)
    m2 = (760, 1570, 1740, 1670)
    end = (760, 1750, 1740, 1850)

    for rect, text in [
        (b1, "用户点击“生成 AI 建议”按钮"),
        (b2, "前端收集 congestion_metrics、predicted_series\n以及热点节点摘要"),
        (b3, "FastAPI /api/llm_decision\n构造交通指挥官 Prompt"),
        (b4, "读取 local_settings 或环境变量\n选择默认 DeepSeek 或可切换 Qwen"),
        (n1, "接口不可用时回退到本地 mock\n返回 fallback_reason"),
        (y1, "接口可用时请求外部 LLM\n解析结构化 JSON 建议"),
        (m1, "统一规范化 strategy_text 与 optimized_adjustments\n并计算 optimized_curve"),
        (m2, "写入 decision_record\n返回 decision_record_id"),
        (end, "前端更新 AI 状态、建议面板\n绿色优化曲线与历史记录"),
    ]:
        draw_box(draw, rect, text)
    draw_diamond(draw, d1, "外部 LLM 接口是否可用？")

    draw_arrow(draw, [bottom_center(b1), top_center(b2)])
    draw_arrow(draw, [bottom_center(b2), top_center(b3)])
    draw_arrow(draw, [bottom_center(b3), top_center(b4)])
    draw_arrow(draw, [bottom_center(b4), top_center(d1)])
    draw_arrow(draw, [left_center(d1), (820, left_center(d1)[1]), (820, 1160), right_center(n1)])
    draw_arrow(draw, [right_center(d1), (1680, right_center(d1)[1]), (1680, 1160), left_center(y1)])
    draw_arrow(draw, [bottom_center(n1), (570, 1300), (1250, 1300), top_center(m1)])
    draw_arrow(draw, [bottom_center(y1), (1930, 1300), (1250, 1300), top_center(m1)])
    draw_arrow(draw, [bottom_center(m1), top_center(m2)])
    draw_arrow(draw, [bottom_center(m2), top_center(end)])
    save_png(image, "图5.3 智能决策流程图.png")


def write_manifest() -> None:
    lines = [
        "论文图片清单",
        "",
        "已重新生成：",
        "1. 图3.1 系统业务流程图.png",
        "2. 图4.1 系统总体架构图.png",
        "3. 图4.2 系统数据存储与SQLite表结构图.png",
        "4. 图4.3 系统功能模块关系图.png",
        "5. 图5.1 模型训练与权重导出流程图.png",
        "6. 图5.2 在线预测处理流程图.png",
        "7. 图5.3 智能决策流程图.png",
        "8. 图5.4 系统主界面.png",
        "9. 图5.5 智能决策与历史记录区域.png",
        "",
        "说明：所有图片均未把图题写进图内；初稿文件未被修改。",
    ]
    (OUTPUT_DIR / "图片清单.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_3_1()
    figure_4_1()
    figure_4_2()
    figure_4_3()
    figure_5_1()
    figure_5_2()
    figure_5_3()
    export_main_ui()
    export_decision_panel()
    write_manifest()


if __name__ == "__main__":
    main()
