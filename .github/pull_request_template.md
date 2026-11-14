## 变更内容

<!-- 一句话说明这个 PR 做了什么 -->

## 涉及目录

- [ ] `harness/`
- [ ] `configs/`
- [ ] `docs/`
- [ ] `tests/`
- [ ] 任务相关代码

## 验证

- [ ] `python -m unittest discover -s tests` 通过
- [ ] `python -m harness.cli status --config ...` 正常
- [ ] 涉及的实验已上传 SwanLab，链接公开可访问

SwanLab 链接：

## 数据与合规

- [ ] 没有提交数据集、模型权重、`.env`、`workdir/`
- [ ] 没有引入 PyTRiO 之外的模型或外部 API
- [ ] 没有把隐藏测试数据或标签写进代码

## 回滚方式

<!-- 如出问题，如何回退：revert 哪个提交或切回哪个 tag -->
