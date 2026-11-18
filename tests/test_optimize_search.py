"""搜索候选集的封闭性与模型点选校验；测试不联网、不训练。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.optimize_search import (PICKS_PER_ROUND, ROOT, build_shortlist, pick_candidates,
                                     run_candidate)


class ShortlistTests(unittest.TestCase):
    def test_shortlists_are_bounded_and_task_specific(self):
        for task in "ABC":
            options = build_shortlist(task, pair_head_ok=False)
            self.assertGreaterEqual(len(options), 12)
            for key, option in options.items():
                with self.subTest(task=task, key=key):
                    self.assertEqual(option["epochs"], int(option["epochs"]))
                    self.assertLessEqual(option["epochs"], 300)
                    self.assertGreater(option["learning_rate"], 0)
                    self.assertLessEqual(option["learning_rate"], 0.01)
                    self.assertNotIn("--pair-head", option["extra_train_args"])
                    if task != "A":
                        self.assertFalse(any(arg.startswith("--sampling") or arg.startswith("--input-noise")
                                             for arg in option["extra_train_args"]))

    def test_pair_head_only_added_when_guard_allows(self):
        self.assertTrue(all("--pair-head" in option["extra_train_args"]
                            for option in build_shortlist("A", True).values()))
        self.assertFalse(any("--pair-head" in option["extra_train_args"]
                             for option in build_shortlist("A", False).values()))

    def test_pair_head_never_leaks_to_other_tasks(self):
        """回归：B/C 的训练器不认 --pair-head，误传会直接 argparse 退出。"""
        for task in "BC":
            for flag in (True, False):
                for option in build_shortlist(task, flag).values():
                    self.assertNotIn("--pair-head", option["extra_train_args"])

    def test_batch_size_is_forwarded_to_trainer(self):
        """回归：batch_size 不传就不会生效，配置标签会与实际训练不一致。"""
        import subprocess
        from unittest.mock import patch
        from harness import baseline
        config = {"python": "python", "profile": "C", "package_root": str(ROOT),
                  "gates": {"max_train_seconds": 60}, "extra_train_args": []}
        completed = subprocess.CompletedProcess([], 0, stdout='{"ok": 1}\n', stderr="")
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            with patch("harness.baseline._run", return_value=completed) as runner:
                baseline.train(config, "t", "v", "p", str(Path(directory) / "out"), 5, 0.001, "s", 512)
            cmd = runner.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--batch-size") + 1], "512")
            self.assertNotIn("--batch-size", baseline.train.__defaults__ or ())

    def test_b_flags_are_supported_by_member_trainer(self):
        for option in build_shortlist("B", False).values():
            args = option["extra_train_args"]
            self.assertIn("--hidden", args)
            self.assertIn("--log1p", args)
            for flag in ("--weight-decay", "--asym"):
                if flag in args:
                    value = float(args[args.index(flag) + 1])
                    self.assertGreaterEqual(value, 0.0)

    def test_c_uses_only_supported_flags(self):
        for option in build_shortlist("C", False).values():
            self.assertEqual(option["extra_train_args"], [])


class PickTests(unittest.TestCase):
    def test_valid_pick(self):
        self.assertEqual(pick_candidates(["a", "b"], ["a", "b", "c"]), ["a", "b"])

    def test_empty_pick_means_stop(self):
        self.assertEqual(pick_candidates([], ["a"]), [])

    def test_rejects_unknown_duplicate_or_too_many(self):
        cases = [(["z"], ["a"]), (["a", "a"], ["a"]), (["a"] * (PICKS_PER_ROUND + 1), ["a"]),
                 ([1], ["a"]), ("a", ["a"])]
        for value, allowed in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                pick_candidates(value, allowed)


class PoolTests(unittest.TestCase):
    def _write(self, directory, pool):
        path = Path(directory) / "pool.json"
        path.write_text(json.dumps(pool), encoding="utf-8")
        return path

    def _valid(self):
        return {task: {f"{task}-x": {"epochs": 5, "learning_rate": 0.001, "extra_train_args": []}}
                for task in "ABC"}

    def test_valid_pool_loads(self):
        from scripts.optimize_search import load_pool
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            self.assertEqual(load_pool(self._write(directory, self._valid())), self._valid())

    def test_head_only_accepts_zero_without_mlp_updates(self):
        from scripts.optimize_search import load_pool
        pool = self._valid()
        pool["A"]["A-x"].update(epochs=0, extra_train_args=["--ethylene-head", "--head-only"])
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            self.assertEqual(load_pool(self._write(directory, pool)), pool)

    def test_new_flags_are_bounded_and_task_specific(self):
        from scripts.optimize_search import validate_extra
        validate_extra("C", ["--condition-normalize", "kmeans6", "--condition-clusters", "6",
                             "--condition-columns", "settings", "--parent-blend-alpha", "0.25"])
        for task, extra in (("B", ["--ethylene-head"]), ("A", ["--condition-clusters", "6"]),
                            ("C", ["--parent-blend-alpha", "nan"]), ("C", ["--condition-clusters", "33"]),
                            ("B", ["--asym"]), ("B", ["0.1"]),
                            ("A", ["--input-noise", "0.01", "--input-noise", "0.02"])):
            with self.subTest(task=task, extra=extra), self.assertRaises(ValueError):
                validate_extra(task, extra)

    def test_pool_rejects_unsafe_values(self):
        from scripts.optimize_search import load_pool
        bad = [("A", {"extra_train_args": ["--rm-rf"]}), ("A", {"epochs": 0}),
               ("A", {"learning_rate": 0.5}), ("A", {"batch_size": 1000}),
               ("B", {"extra_train_args": ["--pair-head"]})]
        for task, patch_value in bad:
            pool = self._valid()
            pool[task][f"{task}-x"].update(patch_value)
            with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
                with self.subTest(task=task, patch_value=patch_value), self.assertRaises(ValueError):
                    load_pool(self._write(directory, pool))


class PublishTests(unittest.TestCase):
    def test_real_candidate_history_and_shared_guidance_are_uploaded(self):
        from unittest.mock import MagicMock
        from scripts.optimize_search import publish
        cloud = MagicMock()
        report = {"task": "A", "guidance": {"receipt": {"response_id": "real-design-id"}}}
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            folder = Path(directory)
            (folder / "candidate").mkdir()
            (folder / "candidate/history.jsonl").write_text(
                json.dumps({"epoch": 27, "loss": 0.1, "validation": {"macro_f1": 0.92}}) + "\n")
            with patch.dict("sys.modules", {"swanlab": cloud}):
                publish(report, folder)
        self.assertEqual(cloud.log.call_args_list[0].kwargs["step"], 27)
        self.assertEqual(cloud.log.call_args_list[0].args[0]["train/loss"], 0.1)
        self.assertEqual(cloud.init.call_args.kwargs["config"]["guidance"], report["guidance"])


class RunCandidateTests(unittest.TestCase):
    def test_nested_round_directory_is_created(self):
        """回归：round-XX/cN-<key> 是两级新目录，必须能一次创建成功。"""
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            root = Path(directory)
            folder = root / "C" / "round-01" / "c1-C-lr0005-e100"
            config = {"profile": "C", "data": {"train": str(ROOT / "README.md"), "validation": str(ROOT / "README.md")},
                      "gates": {"metric": "rmse", "direction": "lower", "min_delta": 0.01}}
            training = {"parent_checkpoint_sha256": "sha256:p", "checkpoint": str(root / "cand.npz"),
                        "training_seconds": 1.0, "configuration": {}}
            before = {"metrics": {"rmse": 51.0}, "groups": {}}
            measured = {"metrics": {"rmse": 50.0}, "groups": {}}
            with patch("scripts.optimize_search.baseline.train", return_value=training), \
                 patch("scripts.optimize_search.baseline.evaluate", return_value=measured), \
                 patch("scripts.optimize_search.state.checkpoint_sha256", return_value="sha256:p"), \
                 patch("scripts.optimize_search.state.checkpoint_sha256", return_value="sha256:p"):
                report, checkpoint, metric = run_candidate(
                    "C", config, build_shortlist("C", False)["C-lr0005-e100"], "C-lr0005-e100",
                    str(root / "parent.npz"), "sha256:p", before, folder, False)
            self.assertTrue((folder / "report.json").is_file())
            self.assertEqual(metric, 50.0)
            self.assertEqual(report["candidate_key"], "C-lr0005-e100")
            self.assertEqual(json.loads((folder / "report.json").read_text())["gate"]["accepted"], True)


if __name__ == "__main__":
    unittest.main()
