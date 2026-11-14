from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "智训引擎赛题协作执行总结.docx"

FONT_CN = "Microsoft YaHei"
FONT_EN = "Aptos"
BLACK = RGBColor(0, 0, 0)
GRID = "D9D9D9"
NAVY = "173F5F"
PALE_BLUE = "EAF2F8"


def font(run, size: float, bold: bool = False, color: RGBColor = BLACK, name: str = FONT_CN):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rfonts = run._element.get_or_add_rPr().rFonts
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)


def fmt(paragraph, *, before=0, after=6, line=1.22, keep_next=False):
    p = paragraph.paragraph_format
    p.space_before = Pt(before)
    p.space_after = Pt(after)
    p.line_spacing = line
    p.keep_with_next = keep_next
    p.keep_together = True
    p.widow_control = True


def remove_paragraph_borders(paragraph):
    pr = paragraph._p.get_or_add_pPr()
    for border in pr.findall(qn("w:pBdr")):
        pr.remove(border)


def style_document(document: Document):
    normal = document.styles["Normal"]
    normal.font.name = FONT_CN
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = BLACK
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT_EN)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_EN)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.22

    title = document.styles["Title"]
    title.font.name = FONT_CN
    title.font.size = Pt(26)
    title.font.bold = True
    title.font.color.rgb = BLACK
    title._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
    title._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)
    title._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    title.paragraph_format.space_before = Pt(24)
    title.paragraph_format.space_after = Pt(8)
    title.paragraph_format.keep_with_next = True
    title_pr = title._element.get_or_add_pPr()
    for border in title_pr.findall(qn("w:pBdr")):
        title_pr.remove(border)

    for name, size, before, after in (
        ("Heading 1", 16, 16, 7),
        ("Heading 2", 12.5, 11, 5),
        ("Heading 3", 11, 8, 4),
    ):
        style = document.styles[name]
        style.font.name = FONT_CN
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = BLACK
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT_EN)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_EN)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = document.styles[name]
        style.font.name = FONT_CN
        style.font.size = Pt(10.5)
        style.font.color.rgb = BLACK
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)


def heading(document: Document, text: str, level: int = 1):
    return document.add_paragraph(text, style=f"Heading {level}")


def body(document: Document, text: str, *, lead: str | None = None, after: float = 6):
    paragraph = document.add_paragraph()
    fmt(paragraph, after=after)
    if lead and text.startswith(lead):
        run = paragraph.add_run(lead)
        font(run, 10.5, bold=True)
        run = paragraph.add_run(text[len(lead):])
        font(run, 10.5)
    else:
        run = paragraph.add_run(text)
        font(run, 10.5)
    return paragraph


def bullets(document: Document, items: list[str]):
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        fmt(paragraph, after=3)
        font(paragraph.add_run(item), 10.3)


def shade(cell, fill: str):
    pr = cell._tc.get_or_add_tcPr()
    node = pr.find(qn("w:shd"))
    if node is None:
        node = OxmlElement("w:shd")
        pr.append(node)
    node.set(qn("w:fill"), fill)


def borders(cell):
    pr = cell._tc.get_or_add_tcPr()
    node = pr.first_child_found_in("w:tcBorders")
    if node is None:
        node = OxmlElement("w:tcBorders")
        pr.append(node)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = OxmlElement(f"w:{edge}")
        tag.set(qn("w:val"), "single")
        tag.set(qn("w:sz"), "6")
        tag.set(qn("w:space"), "0")
        tag.set(qn("w:color"), GRID)
        node.append(tag)


def margins(cell):
    pr = cell._tc.get_or_add_tcPr()
    node = pr.first_child_found_in("w:tcMar")
    if node is None:
        node = OxmlElement("w:tcMar")
        pr.append(node)
    for side, width in (("top", 110), ("start", 110), ("bottom", 110), ("end", 110)):
        tag = OxmlElement(f"w:{side}")
        tag.set(qn("w:w"), str(width))
        tag.set(qn("w:type"), "dxa")
        node.append(tag)


def repeat_header(row):
    pr = row._tr.get_or_add_trPr()
    node = OxmlElement("w:tblHeader")
    node.set(qn("w:val"), "true")
    pr.append(node)
    node = OxmlElement("w:cantSplit")
    pr.append(node)


def cant_split(row):
    pr = row._tr.get_or_add_trPr()
    pr.append(OxmlElement("w:cantSplit"))
    row.height_rule = WD_ROW_HEIGHT_RULE.AUTO


def table(
    document: Document,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    *,
    size: float = 9.2,
    header_fill: str = NAVY,
):
    result = document.add_table(rows=1, cols=len(headers))
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.autofit = False
    result.allow_autofit = False
    result.style = "Table Grid"
    for index, width in enumerate(widths):
        result.columns[index].width = Inches(width)

    header = result.rows[0]
    repeat_header(header)
    for index, (cell, text) in enumerate(zip(header.cells, headers)):
        cell.width = Inches(widths[index])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade(cell, header_fill)
        borders(cell)
        margins(cell)
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fmt(paragraph, after=0, line=1.1)
        font(paragraph.add_run(text), size, bold=True, color=RGBColor(255, 255, 255))

    for row_index, values in enumerate(rows):
        row = result.add_row()
        cant_split(row)
        for col_index, (cell, text) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[col_index])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            shade(cell, "FFFFFF" if row_index % 2 == 0 else PALE_BLUE)
            borders(cell)
            margins(cell)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_index else WD_ALIGN_PARAGRAPH.CENTER
            fmt(paragraph, after=0, line=1.12)
            font(paragraph.add_run(text), size, bold=col_index == 0)
    document.add_paragraph().paragraph_format.space_after = Pt(1)
    return result


def caption(document: Document, text: str):
    paragraph = document.add_paragraph()
    fmt(paragraph, before=2, after=4, line=1.0, keep_next=True)
    font(paragraph.add_run(text), 9, color=RGBColor(55, 65, 81))


def code(document: Document, lines: list[str]):
    paragraph = document.add_paragraph()
    fmt(paragraph, before=2, after=7, line=1.12)
    paragraph.paragraph_format.left_indent = Inches(0.2)
    paragraph.paragraph_format.right_indent = Inches(0.2)
    for index, line in enumerate(lines):
        if index:
            paragraph.add_run().add_break()
        font(paragraph.add_run(line), 9.1, name="Consolas")


def page_break(document: Document):
    paragraph = document.add_paragraph()
    paragraph.add_run().add_break(WD_BREAK.PAGE)
    fmt(paragraph, after=0)


def build():
    doc = Document()
    style_document(doc)
    section = doc.sections[0]
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.82)
    section.right_margin = Inches(0.82)
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)

    title = doc.add_paragraph("智训引擎赛题协作执行总结", style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    remove_paragraph_borders(title)
    subtitle = doc.add_paragraph()
    fmt(subtitle, after=4, line=1.1)
    font(subtitle.add_run("赛题理解、SwanLab 配置、任务分工与首周计划"), 12.5, bold=True)
    meta = doc.add_paragraph()
    fmt(meta, after=18, line=1.0)
    font(meta.add_run("版本 1.0  |  2026 年 11 月 14 日  |  4 人团队内部执行文档"), 9, color=RGBColor(75, 85, 99))

    heading(doc, "执行摘要")
    body(doc, "本赛题要求交付一套能够在无人干预下持续发现模型退化、分析原因、开展实验、评估效果并决定上线或回滚的 Harness。A、B、C 是 Harness 管理的三个工业模型任务，不是一个普通模型训练项目。")
    body(doc, "团队已经确定采用 SwanLab 官方云服务进行多人协作，四个成员使用独立账号加入 crmd_bjut 组织。建模任务按“一人独占一项”分配：成员 2 负责 A，成员 3 负责 B，成员 4 负责 C；Harness、平台接入、Docker、实验规范、集成、报告与提交全部由队长承接。")
    body(doc, "当前优先级是先复现三个基线并冻结接口，再完成三条“读历史、做实验、依据结果决策”的完整记录。平台试运行次数必须节约使用，调参和消融应先在本地完成。")

    heading(doc, "必须遵守的四项约束", 2)
    table(doc, ["约束", "执行要求"], [
        ["运行环境", "Linux，4 核 CPU、8 GB 内存，无 GPU。"],
        ["模型调用", "评测环境仅允许调用平台指定的 PyTRiO 千问模型，禁止其他外部 API。"],
        ["镜像交付", "使用 docker save 归档，总大小不超过 2 GB，不能包含模型权重。"],
        ["实验记录", "使用 SwanLab 完整记录工业模型训练，公开至少三次尝试迭代，并给出证据链。"],
    ], [1.35, 5.35], size=9.5)

    heading(doc, "自主闭环", 2)
    table(doc, ["1  漂移检测", "2  原因诊断", "3  实验优化", "4  效果评估", "5  上线或回滚"], [[
        "识别输入、性能或标签变化",
        "定位问题类别、设备或阶段",
        "选择并执行白名单内的动作",
        "比较主指标、最差阶段和资源成本",
        "满足门禁则上线，否则保留或回滚",
    ]], [1.34, 1.34, 1.34, 1.34, 1.34], size=8.7, header_fill="2F5D7C")

    heading(doc, "一、赛题目标与评分")
    body(doc, "赛题鼓励模型层自迭代和策略层自改进协同工作。模型层可以通过续训、参数调整或权重迁移提高 A/B/C 的任务指标；策略层负责决定何时训练、采用何种动作、是否接受结果以及何时回滚。最终评测首先看训练出的工业模型效果，同时考察闭环过程能否稳定、低成本、可复查地运行。")
    table(doc, ["评分部分", "分值", "主要内容"], [
        ["客观评分", "35", "平均性能提升 15 分，最差阶段与恢复速度 10 分，稳定性 5 分，资源效率 5 分。"],
        ["专家评分", "65", "方法设计 30 分，实验分析 15 分，安全与工业落地 10 分，报告与答辩 10 分。"],
        ["附加分", "最多 10", "扩展性验证与技术创新，总分封顶 100 分。"],
    ], [1.25, 0.85, 4.6])
    caption(doc, "说明：评分结构来自当前平台规则页面，正式提交前仍需核对主办方最新通知。")

    heading(doc, "二、三项工业模型任务")
    body(doc, "竞赛训练包已经提供了预处理后的 JSONL 数据、检查点、续训代码和验证指标。第一阶段不应重新下载并处理原始传感器数据；原始 UCI、XJTU-SY 和 NASA C-MAPSS 链接主要用于数据来源追溯。")
    table(doc, ["任务", "目标与输入", "公开数据边界", "官方基线"], [
        ["A  气体识别", "128 个传感器特征，输出 6 类气体；主指标 Macro-F1。", "训练 445 条来自批次 1，验证 1,244 条来自批次 2，是显式漂移场景。", "Macro-F1 0.7140\nAccuracy 0.8786"],
        ["B  轴承 RUL", "水平和垂直双通道共 34 个特征，输出剩余分钟；指标 RMSE/MAE。", "训练包含 9 根轴承，验证使用另外 3 根；必须按整根轴承隔离。", "RMSE 681.16 分钟\nMAE 563.11 分钟"],
        ["C  发动机 RUL", "3 项运行设置和 21 个传感器值，输出剩余循环；指标 RMSE/MAE/NASA 分数。", "训练 113,089 条，验证 23,049 条；必须按整台发动机隔离，不能使用未来循环。", "RMSE 52.87 循环\nMAE 38.90 循环"],
    ], [1.05, 2.1, 2.25, 1.3], size=8.55)
    body(doc, "任务名称需要特别区分：公开训练包的 A/B/C 是三个任务，而官方讲解中的“私有评测 B 包”是最终排名的另一套同领域数据，不是轴承 RUL 任务 B。", lead="任务名称需要特别区分：")

    page_break(doc)
    heading(doc, "三、SwanLab 多人云协作配置")
    body(doc, "团队采用 SwanLab 官方云服务，不自行维护服务器。该方案满足不同地点、互联网访问、云端数据存储和 3 至 5 人协作需求。组织空间已经建立，组织用户名为 crmd_bjut，显示名称为“从容面队”。")
    heading(doc, "当前已完成", 2)
    bullets(doc, [
        "SwanLab 组织空间已经创建。",
        "项目 Python 3.12 虚拟环境已经建立，SwanLab SDK 版本为 0.10.5。",
        "云端接口连通性检查通过，个人账号登录验证通过。",
        "p00_smoke 测试实验已经成功上传，说明云端记录链路可用。",
        "A、C 基线包的 9 项测试全部通过；B 的功能测试通过，两个打包工具测试因公开包未附带内部脚本而无法运行。",
    ])
    heading(doc, "登录与测试", 2)
    body(doc, "每位成员使用自己的 SwanLab 账号和 API Key。安装、登录和测试命令应在电脑自带的 PowerShell、Windows Terminal 或 VS Code 集成终端中运行，不在网页搜索框运行。")
    code(doc, [
        'cd "E:\\competiton\\人工智能+"',
        r'.\.venv\Scripts\swanlab.exe login',
        r'.\.venv\Scripts\swanlab.exe verify',
        r'$env:TEAM_MEMBER="成员姓名"',
        r'$env:TEAM_PROJECT="industrial-self-evolution"',
        r'$env:TEAM_WORKSPACE="crmd_bjut"',
        r'.\.venv\Scripts\python.exe scripts\swanlab_smoke.py',
    ])
    body(doc, "SwanLab 0.10.x 会把 SWANLAB_PROJECT 和 SWANLAB_WORKSPACE 当作复合配置字段解析。团队脚本改用 TEAM_PROJECT 和 TEAM_WORKSPACE，避免普通字符串触发 JSON 解析错误。")
    heading(doc, "实验记录的验收标准", 2)
    table(doc, ["记录字段", "最低要求"], [
        ["实验目的", "写明要验证的假设和检测到的漂移或退化证据。"],
        ["版本信息", "记录 Git commit、父 checkpoint SHA256、数据版本和运行环境。"],
        ["训练配置", "记录学习率、批大小、轮数、随机种子、损失函数和硬件资源。"],
        ["结果", "记录前后主指标、最差批次或设备结果、显存或内存峰值、耗时。"],
        ["决策", "明确接受、拒绝或回滚，并说明与下一步动作的关系。"],
        ["链接", "每个实验有独立 SwanLab 云端链接，且在未登录状态可访问。"],
    ], [1.5, 5.2])

    heading(doc, "四、四人分工")
    table(doc, ["人员", "唯一主责", "必须交付"], [
        ["队长", "Harness 与系统集成，以及 A/B/C 以外的全部工作", "状态机、PyTRiO、Docker、SwanLab、评价门禁、平台运行、报告和提交。"],
        ["成员 2", "任务 A 气体识别", "基线、至少 3 轮实验、漂移分析、adapter、测试、SwanLab 证据和说明。"],
        ["成员 3", "任务 B 轴承 RUL", "基线、至少 3 轮实验、误差分析、adapter、测试、SwanLab 证据和说明。"],
        ["成员 4", "任务 C 发动机 RUL", "基线、至少 3 轮实验、NASA 分数、adapter、测试、SwanLab 证据和说明。"],
    ], [1.0, 2.15, 3.55])
    body(doc, "“负责一项任务”包括模型、数据边界、指标、实验、adapter、测试和记录整条链路，不是只交一个训练脚本或一张结果截图。队长负责接口与集成，不替成员长期完成模型内部工作。")
    heading(doc, "统一 adapter 接口", 2)
    code(doc, [
        "train(previous_checkpoint, train_batch, config) -> new_checkpoint",
        "predict(checkpoint, inputs) -> platform_output",
        "evaluate(checkpoint, validation_batch) -> metrics",
        "rollback(active_checkpoint) -> previous_checkpoint",
    ])
    body(doc, "接口用于隔离 Harness 与模型内部实现。官方 SDK 到手后只调整 adapter 层，三个成员不应各自定义不同的输入输出协议。")

    heading(doc, "五、队长的具体工作")
    heading(doc, "1  冻结接口和协作规则", 2)
    body(doc, "队长负责建立私有 Git 仓库、分支规则和实验总表。建议分支为 feat/a-gas、feat/b-bearing、feat/c-engine 和 feat/harness。每名成员只修改自己的模型目录，接口变更必须由队长合并并留下审查记录。")
    heading(doc, "2  完成 Harness 闭环", 2)
    body(doc, "把平台输入转换为批次任务，读取当前模型和指标，执行漂移分析，选择白名单动作，调用模型训练，评估候选模型，并依据门禁决定上线或回滚。整个过程需要持久化状态，支持超时、重试和失败降级。")
    heading(doc, "3  接入 PyTRiO 和容器", 2)
    body(doc, "Harness 使用平台指定的千问模型参与分析和规划，但不能依赖它完成所有确定性逻辑。动作选择、文件操作和提交条件必须由规则和 schema 校验控制。容器需在 4 核 8 GB、无 GPU 和无一般外网的条件下完成自测，最终以 docker save 归档提交。")
    heading(doc, "4  管理实验与平台次数", 2)
    body(doc, "为全队建立实验台账和试运行台账。每次平台试运行都要登记目的、候选版本和预期验证内容。本地未跑通、镜像超限或输出协议未验证时，不申请试运行。")
    heading(doc, "5  负责最终材料", 2)
    body(doc, "统一整理系统镜像、模型配置、源代码依赖、复现说明、SwanLab 链接、设计说明、运行说明、开源合规、技术报告和演示视频。提交前按代码版本、数据版本和镜像 digest 做一次完整复现审计。")
    heading(doc, "每天的管理节奏", 2)
    table(doc, ["时间", "动作"], [
        ["上午 9:30", "15 分钟站会，每人只报完成项、今天交付、阻塞和是否需要平台试运行。"],
        ["下午", "抽查一条新实验，检查父 checkpoint、数据隔离、指标来源和决策依据。"],
        ["晚上", "合并通过的代码，更新实验台账，给候选版本打 tag，检查云端链接是否公开。"],
    ], [1.2, 5.5])

    heading(doc, "六、首周推进安排")
    table(doc, ["日期", "验收目标"], [
        ["11 月 14 日", "人员分工、Git 仓库、SwanLab 实验总表、接口草案和主办方问题清单完成。"],
        ["11 月 15 日", "成员 2/3/4 分别复现 A/B/C 基线，结果进入 SwanLab。"],
        ["11 月 16 日", "三个任务的漂移与错误分析完成，队长冻结动作白名单。"],
        ["11 月 17 日", "Harness 完成第一条自动闭环记录。"],
        ["11 月 18 日", "第二条闭环包含一次拒绝或回滚，状态能够延续。"],
        ["11 月 19 日", "第三条闭环完成，三条记录的指标和资源成本可比较。"],
        ["11 月 20 日", "本地 10 轮模拟、镜像大小检查和 4 核 8 GB 自测通过。"],
    ], [1.2, 5.5])

    heading(doc, "七、主要风险与处理")
    table(doc, ["风险", "影响", "处理"], [
        ["Harness SDK 和容器接口文档尚未齐备", "无法确定镜像入口、输入输出协议和健康检查。", "队长立即向主办方索取；先按内部 adapter 开发，不把未知平台接口写死。"],
        ["评测环境禁止一般外网但要求 SwanLab 云记录", "运行时可能无法直接上传训练记录。", "书面确认 SwanLab 是否在白名单；否则设计离线记录与人工同步流程。"],
        ["队长承担模块过多", "模型交付延期会直接拖住集成和提交。", "成员必须提交可运行 adapter、测试和三次实验；未达标的模块不进入集成。"],
        ["平台试运行次数有限", "过早调试会耗尽排名的关键名额。", "全队共用次数台账，本地批处理模拟通过后才允许第一次试运行。"],
        ["B 包存在两个打包测试缺失", "容易误判为模型代码故障。", "将其视为公开包缺少内部打包脚本；以续训、预测、检查点测试通过为准。"],
    ], [1.75, 2.15, 2.8], size=8.8)

    heading(doc, "八、当前应执行的决策")
    bullets(doc, [
        "采用 SwanLab 官方云服务，不自行部署服务器。",
        "成员 2、3、4 分别独占 A、B、C，其余全部由队长承接。",
        "主优化在本地完成，平台试运行只验证接口、容器和完整闭环。",
        "以训练包中的公开 JSONL 和检查点为开发依据，不优先重建原始特征。",
        "至少准备三次不同类型的完整决策记录，并保证每个实验有云端证据。",
        "任何候选版本只有通过指标、稳定性、成本和回滚测试后才允许提交。",
    ])
    page_break(doc)
    heading(doc, "附录一  最终提交检查")
    table(doc, ["检查项", "完成标准"], [
        ["系统镜像", "docker save 归档小于 2 GB，不含模型权重，Linux 环境可启动。"],
        ["代码与配置", "Git commit 可追溯，模型配置、依赖和父 checkpoint 信息齐全。"],
        ["SwanLab", "至少三次训练迭代记录公开可访问，链接与实验台账一致。"],
        ["Harness", "无人干预运行，包含漂移检测、归因、实验、评估和回滚。"],
        ["材料", "系统说明、运行说明、复现步骤、合规声明、技术报告和演示视频完整。"],
        ["最终回归", "在近似评测环境中完成全流程、失败恢复和资源限制测试。"],
    ], [1.5, 5.2])
    heading(doc, "建议的提交顺序", 2)
    bullets(doc, [
        "冻结最终 Git commit，并确认所有模型和 Harness 代码都能从该版本重建。",
        "构建并保存 Linux 镜像，检查文件大小、模型调用配置和敏感信息泄漏。",
        "在接近 4 核 8 GB 的资源限制下执行端到端回归，保存运行日志和结果。",
        "核对 SwanLab 公开链接、材料清单和平台试运行次数后，再提交正式版本。",
    ])

    doc.core_properties.title = "智训引擎赛题协作执行总结"
    doc.core_properties.subject = "赛题理解、SwanLab配置、任务分工与首周计划"
    doc.core_properties.author = "4人参赛团队"
    doc.core_properties.keywords = "智训引擎, SwanLab, Harness, 工业模型, 竞赛"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
