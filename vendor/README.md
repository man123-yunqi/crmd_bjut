# 官方竞赛 SDK 来源

`contest-harness-sdk-1.0.2/` 来自赛事主办方发布的下载包：

- 文档：<https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.2.md>
- 下载：<https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.2.tar.gz>
- 取得日期：2026-11-17
- 原归档 SHA256：`c676c8beeef69cece9cbec5a633d05dbb9832eb22b6f761913f2315bd1f85133`

原 SDK 源码、模板和测试不作修改。构建产生的 build、egg-info 和 Python 缓存不纳入版本管理。
SDK 分发包没有独立 LICENSE 文件，不擅自声明其开源许可证；仅按赛事用途使用，对外再分发前应核对主办方授权。
镜像只复制运行 SDK 所需的 pyproject、README、包源码及官方入口模板，不包含官方 live 测试或示例采样客户端。

离线回归：在本仓库根目录运行 `python scripts/test_sdk_offline.py`，不要运行 `tests/test_live.py`。
