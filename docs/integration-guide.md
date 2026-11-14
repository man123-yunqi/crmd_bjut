# 后期整合指南

目标：成员代码合并后，用一条命令完成检查、证据导出和提交包生成。

## 一、整合产物

```
evidence/                          # 自动导出，gitignore
├── validation-a/b/c.json          # 平台验证 JSON 草稿
├── decisions-a/b/c.json           # Harness 决策记录
├── summary.md / summary.json      # 证据摘要
└── manifest.json                  # 文件 SHA256

dist/
├── 智训引擎—队伍名称—队长姓名/     # 提交包目录
└── 智训引擎—队伍名称—队长姓名.zip  # 可直接邮件发送
```

## 二、整合前准备

1. **成员代码已合并到 `main`**
   - 每个成员的 `tasks/<任务>/baselines` 已提交
   - 三个目录能独立跑通自己的实验

2. **填写 `configs/team.json`**

```json
{
  "team_name": "从容面队",
  "captain": "yunqi",
  "advisor": "",
  "email": "dengheng_bjut@163.com"
}
```

3. **有可用的 Harness 记录**
   - 默认读取 `configs/harness-{a,b,c}.member.json` 对应的 `workdir/*-member`
   - 没有成员记录时回退到 `configs/harness-{a,b,c}.example.json` 的 `workdir/a/b/c`

## 三、一条命令

```bash
source ~/.venvs/aiplus/bin/activate
cd <仓库根目录>
python scripts/integrate.py all --team 从容面队 --captain yunqi
```

它依次执行：

1. **check**
   - 编译 `harness/`、`tasks/`、`scripts/`、`tests/`
   - 运行 13 项单元测试
   - 校验所有 `configs/harness-*.json`
   - 导入三个 `tasks/<任务>/adapter.py`，检查四个接口函数
2. **evidence**
   - 从每个任务的 `state.json` 和 `decisions.jsonl` 导出
   - 生成 validation JSON、决策记录、摘要和 manifest
3. **package**
   - 生成 `dist/智训引擎—队伍名称—队长姓名/`
   - 包含方法说明、验证 JSON、运行说明、源代码、附件
   - 自动打包成同名 zip

## 四、也可以分步执行

```bash
python scripts/integrate.py check        # 只检查
python scripts/integrate.py evidence     # 只导出证据
python scripts/integrate.py package      # 只生成提交包
```

`check` 失败时 `all` 会停止，便于先修问题。

## 五、提交包结构

```
智训引擎—队伍名称—队长姓名/
├── 01_方法说明/方法说明.md
├── 02_验证JSON/validation-a.json, validation-b.json, validation-c.json
├── 03_运行说明/运行说明.md
├── 04_源代码/
│   ├── harness/
│   ├── tasks/
│   ├── configs/
│   ├── scripts/          # 已排除浏览器调试脚本
│   ├── tests/
│   ├── docs/
│   ├── README.md
│   └── requirements.txt
└── 05_附件/
    ├── Harness证据摘要.md
    ├── decisions-a/b/c.json
    ├── SwanLab链接.md
    └── 合规声明.md
```

不包含：训练数据、模型权重、`.env`、`workdir/`、镜像文件、`.venv`。

## 六、生成后必须手工补的

自动生成的是骨架，下面几项必须人工确认：

- [ ] `01_方法说明/方法说明.md`：补充你们自己的设计细节、实验分析、结论
- [ ] `02_验证JSON/`：按《校赛选拔规则》核对字段和文件名
- [ ] `05_附件/SwanLab链接.md`：填入至少 3 条公开链接
- [ ] `05_附件/合规声明.md`：逐项勾选并签名
- [ ] 压缩包名称：`智训引擎—队伍名称—队长姓名`
- [ ] 邮件主题与压缩包名称一致，发送到 `dengheng_bjut@163.com`
- [ ] 填写校赛群里的在线收集表
- [ ] 平台提交（模型/代码/容器/镜像）单独完成，截止同样是 11/18 17:00

完整清单见 [`docs/submission-checklist.md`](submission-checklist.md)。

## 七、成员代码如何进入整合

1. 成员把官方 `baselines/` 复制到 `tasks/<任务>/baselines` 并提交
2. 队长合并分支后，用成员配置跑一轮：

```bash
python -m harness.cli init --config configs/harness-a.member.json --force
python -m harness.cli run  --config configs/harness-a.member.json --batch <批次目录>
```

3. 再执行 `integrate.py all`，证据会自动优先读取成员记录

如果成员还没复制 `baselines/`，`check` 会给出 warning，不会静默通过。

## 八、时间建议

| 时间 | 动作 |
| --- | --- |
| 11/16 18:00 | 成员硬截止，停止接收新实验 |
| 11/16 22:00 | 验收三个分支，合并到 main |
| 11/17 12:00 | 第一次 `integrate.py all`，检查包结构 |
| 11/17 18:00 | 补齐 SwanLab 链接和方法说明初稿 |
| 11/18 09:00 | 最终回归，重跑 `all` |
| 11/18 12:00 | 核对命名与邮件，发送 |
| 11/18 15:00 | 完成平台提交和在线收集表 |

`evidence/` 和 `dist/` 都已加入 `.gitignore`，不会污染仓库。
