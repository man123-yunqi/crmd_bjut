# 模型与平台调用约束（智训引擎）

> **SDK 更新（2026-11-17）**：以下直连 PyTRiO、Key 注入容器及无调用兜底的说明
> 仅适用于历史开发实验。正式平台使用 `rnd.model()` 宿主 RPC，Key 留在平台，
> 每轮必须有真实回执。现行细节见 [`sdk-integration.md`](sdk-integration.md)。

依据：2026-11-06 腾讯会议赛题解读与答疑逐字稿。评测时的硬约束，
Harness 必须按此设计，不能依赖任何外部模型或网络。

## 一、必须遵守的约束

| 约束 | 内容 | 原文要点 |
| --- | --- | --- |
| 网络 | 评测环境**不能访问外部 API**，不能联网搜索 | “评测系统所在的环境是不可以访问外部 API 的……只允许访问 PyTRiO 的模型服务” |
| 模型来源 | 只允许 PyTRiO 平台提供的模型 | “只允许访问 PyTRiO 的模型服务” |
| 可选模型 | **仅两个**：千问 3.8-27B、千问 3.5-4B | “平台上就只有一个 4B 的和一个 3.8 的 27B……只有这两个模型可选” |
| 其他模型 | 禁止 DeepSeek 等外部模型 | “deepseek harness 的模型不可以使用，因为也需要调用外部 API” |
| Embedding | **不允许使用 Embedding 模型** | “不可以使用 Embedding 模型，因为运行环境不含 GPU” |
| NLP 技术 | 允许使用传统 NLP 方法 | “可以使用 NLP 技术” |
| 权重 | 模型权重不能打包进镜像 | “严禁将模型权重打包进提交包” |
| 后训练 | 可在千问 27B 上做后训练，平台会分配独立模型 ID | “可以做后训练，后训练的结果也可以调用……会有一个单独的模型 ID” |
| API 协议 | PyTRiO 提供标准 **OpenAI 兼容 API** | “petrel 提供了标准的 openai API” |
| 记录 | 必须用 SwanLab 记录实验，且记录公开 | “Swan Lab 是必须要去使用的……改成公开的” |

转写中 “petrel / py trial / py 摄” 均指 **PyTRiO**。

## 二、对 Harness 架构的硬性影响

### 1. 模型层只能有一个出口

```
Harness
  └── LLMClient（唯一出口）
        ├── base_url: PyTRiO 提供的入口（环境变量注入）
        ├── api_key: 环境变量注入，禁止写进镜像
        └── model: qwen3.8-27b（默认） / qwen3.5-4b（挑战）
```

- 不写死 endpoint 和模型 ID，全部走配置。
- 任何其他 HTTP 出口（搜索、第三方 API、Embedding 服务）都必须不存在。
- 代码里搜索并禁止 `requests` 调用非 PyTRiO 域名，或统一走一个受控客户端。

### 2. LLM 只做“建议”，不做“执行”

- 漂移归因、实验设计、自然语言说明可以让 LLM 参与。
- **动作选择、文件操作、上线/回滚门禁必须由规则和 schema 校验决定**，
  不能让 LLM 直接改文件或绕过门禁。
- LLM 超时、限流、返回非法 JSON 时，必须有无模型兜底路径，闭环不能中断。

### 3. 无 Embedding 的替代方案

- 禁止调用 Embedding 服务，也不要尝试把 Embedding 模型塞进镜像。
- 需要相似度/聚类时，用 NumPy 实现统计特征、哈希 n-gram、TF-IDF 等轻量方法；
  这些是代码，不是模型服务。
- 控制镜像体积，评测环境无 GPU，CPU 方法优先。

### 4. Token 与资源分

- 4B 成功时资源分和客观分更高（官方答疑明确）。
- 建议策略：默认 27B 保证成功率，4B 作为可切换配置参与对比实验。
- Harness 要记录每次调用的 token 数、耗时、失败次数，作为资源效率证据。
- 对 LLM 结果做缓存：同一批次、同一提示词不重复调用。

### 5. 离线与 SwanLab

- 评测环境无外网，SwanLab 云端可能不可达。
- 记录要能**离线生成**，退化为本地文件，赛后或评测后补传。
- 需要向主办方书面确认 SwanLab 是否在白名单；未确认前不要假设可直连。

### 6. 后训练模型

- 如果使用 PyTRiO 后训练，模型 ID 由平台分配，作为配置项注入。
- 记录基础模型、后训练数据版本、模型 ID、调用时间。
- 仍然不能把权重或训练数据打进镜像。

## 三、选型建议

| 方案 | 优点 | 风险 | 建议 |
| --- | --- | --- | --- |
| 27B 打底 | 官方推荐，成功率高 | 资源分较低 | 默认配置 |
| 4B 挑战 | 资源分、客观分更高 | 能力弱，可能跑不出闭环 | 做 A/B 对比，作为加分项 |
| 27B + 后训练 | 可提升特定任务表现 | 训练成本、配额 | 有余力再做 |

## 四、提交前合规检查

- [ ] 镜像内没有模型权重、训练数据、API Key
- [ ] 所有模型调用只指向 PyTRiO，且 endpoint/模型 ID 来自环境变量
- [ ] 代码中没有其他外部 API 调用（搜索、Embedding、第三方模型）
- [ ] 无 Embedding 依赖；相似度方法为纯 CPU 代码
- [ ] LLM 不可用时有规则兜底，闭环可完成
- [ ] 每次 LLM 调用记录 token 数、耗时、模型 ID
- [ ] SwanLab 记录公开，且有离线兜底
- [ ] 4B/27B 切换只需改配置，不改代码

## 四·补充：本队 PyTRiO 实测信息（2026-11-14）

- 控制台：https://pytrio.com/dashboard ，团队空间「从容面队」，当前 1 名成员。
- **余额：¥0.00，权重数：0** —— 直接调用可能因余额不足失败，必须尽快确认配额来源。
- OpenAI 兼容地址：`https://pytrio.com/api/openai/v1`
- 模型 ID（用于 `model` 字段）：
  - `Qwen/Qwen3.8-27B`（64k 上下文，Dense 27B）
  - `Qwen/Qwen3.5-4B`（64k 上下文，Dense 4B）
- 计费（每百万 token）：

  | 模型 | PREFILL | 缓存 PREFILL | SAMPLE | TRAIN |
  | --- | --- | --- | --- | --- |
  | Qwen3.5-4B | ¥1.49 | ¥0.30 | ¥4.54 | ¥4.54 |
  | Qwen3.8-27B | ¥3.15 | ¥0.63 | ¥25.29 | ¥18.53 |

- Python SDK：`pip install -U pytrio`；`trio login` 粘贴 API Key。
- 环境变量：`PYTRIO_API_KEY`、`PYTRIO_BASE_URL`、`PYTRIO_ENV`、`PYTRIO_LOG_LEVEL`。
- API Key 形如 `trio_...`，在控制台「API Key」页复制；**不要写进代码或镜像**。
- 官方文档：https://docs.pytrio.com/ （OpenAI API、环境变量、模型列表等）。
- 官方 Agent Skill：`npx skills add SwanHubX/pytrio-skill -g -y`（可选，需 Node）。
- **连通性实测（2026-11-14）**：使用 `Qwen/Qwen3.5-4B` 发最小请求，
  HTTP 409，错误 `billing insufficient balance` / `insufficient_quota`。
  说明 Key、地址、模型 ID 都有效，但**余额为 0 时无法调用**。
  充值 ¥2 后复测通过（HTTP 200）。

### 调用方式（已验证）

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://pytrio.com/api/openai/v1",
    api_key=os.environ["PYTRIO_API_KEY"],
)
resp = client.chat.completions.create(
    model="Qwen/Qwen3.5-4B",          # 或 Qwen/Qwen3.8-27B
    messages=[{"role": "user", "content": "..."}],
    max_tokens=256,
    temperature=0,
    extra_body={"enable_thinking": False},   # 关键
)
text = resp.choices[0].message.content
```

### 关于“思考”（重要）

- 两个模型默认开启思考，内容写进 `message.reasoning`，`message.content`
  可能为空，且推理 token 照常计费。
- `chat_template_kwargs` **不被支持**（HTTP 400）；`/no_think` 也无效。
- **`enable_thinking: false` 作为顶层请求字段有效**，必须通过
  `extra_body` 传入。实测效果：

  | 请求 | 思考开 | 思考关 |
  | --- | --- | --- |
  | 回复 OK | 111 tokens | 17 tokens |
  | JSON 决策 | 1331 tokens（推理 1225） | 105 tokens |

- 关闭思考后 JSON 输出干净、可直接解析；Harness 默认应关闭思考，
  仅在确实需要复杂分析时开启，并给足 `max_tokens`（≥ 2048）。
- 即使关闭思考，也要对 `content` 做 JSON 提取与 schema 校验，
  失败则重试或走规则兜底。

### 实测延迟（2026-11-14，同一提示、关闭思考）

| 模型 | 耗时 | token |
| --- | --- | --- |
| Qwen3.5-4B | 288 秒 | 418 |
| Qwen3.8-27B | **1.7 秒** | 434 |

4B 当时队列明显拥塞。虽然 4B 单价更低，但 Harness 诊断默认使用 **27B**
以保证闭环时效；4B 保留为可切换配置，用于成本对比实验。

## 五、需要向主办方确认的问题

1. PyTRiO 的 endpoint、鉴权方式、模型 ID 命名，如何在容器内注入？
2. 千问 3.8-27B 和 3.5-4B 的 token 配额、限流、超时限制是多少？
3. 评测环境是否允许访问 SwanLab？不允许时官方是否提供回传接口？
4. 后训练模型的模型 ID 如何申请、何时分配？
5. 单次闭环允许的最大模型调用次数和最大耗时是多少？
6. **校赛阶段如何获得 PyTRiO 调用额度？** 当前团队空间余额为 ¥0.00，
   500 元代金券按讲解属于企业赛阶段，校赛阶段需要明确充值方式或平台统一配额。
