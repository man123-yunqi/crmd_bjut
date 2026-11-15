# 5 分钟演示视频脚本

> 平台要求：≤5 分钟、MP4 / H.264 / 1080p / ≤6 Mbps。
> 录制前先跑一遍完整闭环，确保命令无报错、SwanLab 链接可打开。

## 0:00–0:30 开场

画面：仓库首页或 Harness 结构图。

旁白：

> 我们交付的是智训引擎赛道的自进化 Harness，不是单一模型。
> 它在无人干预下完成漂移检测、诊断、实验、评估和上线/回滚，
> 管理 A/B/C 三个 CPU 工业模型。

## 0:30–1:20 架构

画面：`docs/harness.md` 的目录结构或架构图。

旁白：

> 左侧是批次数据和历史状态；中间是漂移检测、诊断、动作白名单和门禁；
> 右侧是训练产物、SwanLab 和决策日志。
> LLM 只负责分析建议，动作和门禁由规则和 schema 决定。

## 1:20–3:10 现场跑一个闭环

画面：WSL 终端，执行：

```bash
source ~/.venvs/aiplus/bin/activate
python -m harness.cli init --config configs/harness-a.member.json --force
python -m harness.cli run  --config configs/harness-a.member.json \
  --batch <批次目录> --llm
python -m harness.cli status --config configs/harness-a.member.json
```

旁白（边跑边解释）：

> 初始化从批次 1 建立漂移参考并评估基线；
> 这一轮检测到 PSI 和 KS 的变化，LLM 给出诊断，规则确认动作；
> 训练后门禁比较主指标和最差分组，决定接受、拒绝或回滚；
> 状态和决策写入 decisions.jsonl，可以在未登录的 SwanLab 链接里复查。

## 3:10–4:00 决策记录与回滚

画面：打开 `workdir/a/decisions.jsonl` 或 `dist/.../decisions-a.json`。

旁白：

> 这是三条完整记录：第一条因提升不足被拒绝；
> 第二条门禁通过并上线；第三条演示性能下滑后的回滚。
> 每条都有漂移证据、动作、前后指标和结论。

## 4:00–4:40 资源与合规

画面：`docker images`、`dist/harness.tar` 大小、SwanLab 页面。

旁白：

> 镜像在 4 核 8 GB、无网络下自测通过，归档 62 MiB，不含数据和权重。
> 只调用 PyTRiO 千问模型，不使用 Embedding 或其他外部 API。
> 实验记录全部公开。

## 4:40–5:00 结尾

画面：仓库地址、镜像 digest、SwanLab 链接。

旁白：

> 代码、镜像、实验记录和运行说明都已准备好，可复现、可回滚。

## 录制检查清单

- [ ] 分辨率 1080p，H.264，码率 ≤6 Mbps
- [ ] 时长 ≤5 分钟
- [ ] 命令一次跑通，无红色报错
- [ ] SwanLab 链接未登录可访问
- [ ] 不出现 API Key、密码
- [ ] 字幕或旁白清晰
