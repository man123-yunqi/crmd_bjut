"""官方 SDK 的选手模块；保留本地 harness.cli 作为离线开发入口。"""

TASKS = ("classification", "regression")


def train(rnd):
    from harness.sdk_runner import train as run

    return run(rnd)


def predict(sample, model_dir):
    from harness.sdk_predict import predict as run

    return run(sample, model_dir)
