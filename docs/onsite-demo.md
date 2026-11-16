# 11/21 现场平台操作评测清单

时间：11 月 21 日 8:30，提前 15 分钟签到
地点：另行通知
方式：自带电脑，登录平台完成运行演示

## 一、出发前准备

- [ ] 笔记本电量充足，带电源
- [ ] Docker 镜像已导出：`dist/harness.tar`
- [ ] 镜像已在本机 `docker load` 验证
- [ ] A/C 的官方训练包已复制到本机
- [ ] 演示批次目录已准备：`train.jsonl` + `validation.jsonl`
- [ ] 输出目录为空，权限可写
- [ ] 断网测试通过

## 二、现场启动

```bash
docker load -i harness.tar
docker run --rm \
  --platform linux/amd64 \
  --cpus=4 -m 8g --network none \
  -v /path/to/package:/workspace/package:ro \
  -v /path/to/batch:/workspace/batch:ro \
  -v /path/to/output:/workspace/output \
  -v /path/to/state:/workspace/state \
  -e TASK=A \
  aiplus-harness:dev run
```

查看结果：

```bash
cat /path/to/output/decision.json
cat /path/to/output/validation.json
```

## 三、5 分钟演示顺序

1. 说明交付物：Harness 镜像、三个任务、五步闭环
2. 展示 `docker load` 和镜像信息
3. 跑一次 A 或 C 的完整闭环
4. 打开 `decision.json`，说明漂移、动作、门禁、决策
5. 打开 `checkpoint.npz` 和 `artifact_manifest.json`，说明产物 ≤64 MiB
6. 打开 SwanLab 公开链接，说明实验记录

## 四、降级方案

| 故障 | 处理 |
| --- | --- |
| Docker 启动失败 | 改用 WSL 直接跑 `python -m harness.cli run` |
| 平台无网络 | LLM 自动回退规则诊断，闭环仍可完成 |
| 批次缺失 | 使用预置的 `public/train.jsonl` 和 `public/validation.jsonl` |
| 时间不够 | 只跑 A（约 6 秒）或 C（约 70 秒） |
| 现场禁止 Docker | 用 WSL 环境演示，展示相同决策记录 |

## 五、不要做的事

- 不要现场重新构建镜像（提前构建好）
- 不要依赖网络下载依赖或数据
- 不要使用未验证的新配置
- 不要在演示机上暴露 API Key
