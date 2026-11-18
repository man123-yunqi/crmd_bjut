# SDK 版容器合同

当前平台协议为 `contest.harness.workspace.v2`，使用官方 `contest_harness==1.0.2`。
完整说明与离线复现命令见 [`sdk-integration.md`](sdk-integration.md)。

## 正式入口

```text
python3 /app/harness.py describe
python3 /app/harness.py train
python3 /app/harness.py predict
```

镜像默认命令为 `train`。`describe` 输出一行声明 JSON；训练必须由平台发送 start 帧后进行双向 JSONL 通信，不能单独启动后等待扫描某个数据目录。

- `/app`、`/data`、`/previous`、`/state`、`/model` 为只读；只在 `/workspace` 和 `/tmp` 写入。
- 公开数据路径由任务合同给出，默认 `/data/train.jsonl` 与 `/data/validation.jsonl`。
- 本轮必须使用平台声明并经 SDK 校验的父检查点。
- API Key 仅保存在平台；镜像通过 SDK 宿主 RPC 调用指定模型，不直连外部服务。
- 每轮必须引用至少一次实际模型调用回执；预算充足时本实现通常调用两次：诊断和测量后的选择。预算不足时可在已有真实回执的前提下保守保留父模型，不伪造第二次调用。
- 本地评估/训练失败或候选上传预检超限时可保留父产物；可选状态上传超限或本地计算截止时跳过保存，并在 stderr 与 finish 配置中记录原因。宿主 RPC/回执错误仍明确失败，不能假装保存或提交成功。
- 候选、状态、历史恢复、最终选择均通过 SDK，不能只写一个输出文件就退出。
- 预测从 stdin 逐行读取 task/inputs，使用 `/model` 的选中产物，逐行输出并刷新。
- 候选和状态各自最多 64 个普通文件、64 MiB，并遵守本轮更小的上传预算。

## 本地兼容入口（不是平台合同）

原本地演示仍可以使用 `/workspace/package`、`/workspace/batch`、`/workspace/output` 和可写的 `/workspace/state`：

```text
docker run ... aiplus-harness:sdk-v2 run
docker run ... aiplus-harness:sdk-v2 local-predict
```

`run` 是旧本地闭环，`local-predict` 是旧文件式预测。**`predict` 已切换为正式 SDK 逐行预测，不能再用于旧请求文件模式。**
旧 `scripts/test_container.sh` 仅测试兼容入口；平台适配验收必须使用 `scripts/sdk_smoke.py --image ...`。

Windows/WSL 上的完整受限环境验收、候选格式和异常处理详见仓库 `docs/sdk-integration.md`。
