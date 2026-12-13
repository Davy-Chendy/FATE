"""Run with python -m unittest discover -s tests."""

import csv
import os
import tempfile
import unittest
from collections import Counter
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

from fate.config import CHECKPOINTS, TABLE, local_paths, weights
from fate.data import GENERATORS, prepare_command
from fate.recipes import EVALUATORS, auxiliary
from fate.results import report, write_json
from fate.smoke import example
from fate.source import training_command
from tta_library.fate import fate_loss


class AlgorithmTest(unittest.TestCase):
    def test_predict_update_reset(self):
        self.assertEqual(example(), ["norm.weight", "norm.bias"])

    def test_kl_direction_and_anchor_gradient(self):
        anchor = torch.tensor([[2.0, -1.0, 1.0], [-2.0, -1.0, 1.0]], requires_grad=True)
        probe = torch.tensor([[0.0, 1.0, -2.0], [1.0, 1.0, 2.0]], requires_grad=True)
        fate_loss(probe, anchor).backward()
        self.assertIsNone(anchor.grad)
        expected = (probe.detach().softmax(1) - anchor.detach().softmax(1)) / len(probe)
        torch.testing.assert_close(probe.grad, expected)


class RecipeTest(unittest.TestCase):
    def test_table_coverage(self):
        self.assertEqual(len(TABLE), 308)
        self.assertEqual(len({r.key for r in TABLE}), len(TABLE))
        self.assertEqual(
            Counter(r.task for r in TABLE), dict(classification=72, segmentation=84, depth=56, detection=96)
        )
        self.assertEqual(len({(r.task, r.method) for r in TABLE}), 28)
        self.assertEqual(len({r.target for r in TABLE}), 11)
        self.assertEqual({(r.source, r.backbone) for r in TABLE}, set(CHECKPOINTS))
        self.assertEqual(len(CHECKPOINTS), 20)

    def test_every_command(self):
        paths = local_paths()
        for run in TABLE:
            with self.subTest(key=run.key):
                source = paths["weights"] / run.checkpoint["file"]
                cache, prepare = auxiliary(run, paths, source)
                argv = EVALUATORS[run.task](run, paths, source, paths["output"], cache, False)
                self.assertIn(str(source), argv)
                for option in ("--max-samples", "--max-batches", "--max-samples-per-domain"):
                    if option in argv:
                        self.assertEqual(argv[argv.index(option) + 1], "0")
                if run.target in ("imagenet-a", "imagenet-r"):
                    expected = (
                        "bilinear"
                        if run.backbone == "dinov3" and run.method in ("noadapt", "fate")
                        else "bicubic"
                    )
                    self.assertEqual(argv[argv.index("--resize-interpolation") + 1], expected)
                self.assertEqual(run.lr == 0, run.method == "noadapt")
                if run.method in {"whw", "fate+whw"}:
                    self.assertNotIn("--amp", argv)
                    self.assertEqual(argv[argv.index("--batch-size") + 1], "4")
                    self.assertIn(str(cache), prepare)
                if run.method == "fate+whw":
                    self.assertEqual(argv[2], "tasks.detection2d.eval_fate_whw")
        for task, backbone in CHECKPOINTS:
            with self.subTest(task=task, backbone=backbone):
                train = training_command(task, backbone, paths)
                self.assertIn("--drop-path-rate", train)
                self.assertEqual(train[train.index("--drop-path-rate") + 1], "0.1")

    def test_fate_evaluator_arguments(self):
        paths = local_paths()
        for run in TABLE:
            if run.method != "fate":
                continue
            with self.subTest(key=run.key):
                source = paths["weights"] / run.checkpoint["file"]
                argv = EVALUATORS[run.task](run, paths, source, paths["output"], None, False)
                self.assertEqual(argv[argv.index("--method") + 1], "fate")
                evaluator = import_module(argv[2])
                parse = evaluator.get_args if run.target == "imagenet-c" else evaluator.parse_args
                with patch("sys.argv", argv[2:]):
                    args = parse()
                self.assertEqual(args.method, "fate")
                if run.target == "imagenet-c" or run.task == "segmentation":
                    self.assertEqual(args.fate_lr, run.lr)
                else:
                    self.assertEqual(args.lr, run.lr)
                if run.task == "segmentation":
                    self.assertEqual(args.fate_loss, "hard_ce")
                if run.task == "detection":
                    self.assertEqual(args.detection_prob_model, "categorical")
                    self.assertEqual(args.adapt_optimizer, "adam")

    def test_saved_method_and_loss_names(self):
        from tasks.segmentation.eval_tta import parse_args

        argv = [
            "eval",
            "--checkpoint",
            "model.pth",
            "--method=consistency",
            "--consistency-loss",
            "soft_kl",
        ]
        with patch("sys.argv", argv):
            args = parse_args()
        self.assertEqual(args.method, "fate")
        self.assertEqual(args.fate_loss, "soft_kl")

    def test_local_override_and_digest_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            local = root / "paths.toml"
            local.write_text(
                f'data = "{root}"\nweights = "{root}/model files"\n[datasets]\nimagenet-a = "images"\n'
            )
            with patch.dict(os.environ, FATE_PATHS=str(local)):
                paths = local_paths()
            self.assertEqual(paths["imagenet-a"], root / "images")
            self.assertEqual(paths["imagenet-r"], root / "imagenet-r")
            run = TABLE[0]
            path = paths["weights"] / run.checkpoint["file"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                weights(run, paths)

    def test_data_generation_uses_local_paths(self):
        paths = local_paths()
        for target, (_, source, _) in GENERATORS.items():
            with self.subTest(target=target):
                command = prepare_command(target, paths)
                self.assertIn(str(paths[source]), command)
                self.assertEqual(command[command.index("--output-root") + 1], str(paths[target]))

    def test_report_requires_full_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            r = TABLE[0]
            case = root / r.key
            case.mkdir(parents=True)
            result = dict(
                samples=r.samples, checkpoint=r.checkpoint["sha256"], key=r.key, lr=r.lr, value=42.0
            )
            write_json(case / "score.json", result)
            report(root)
            with (root / "scores.tsv").open() as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(rows[0]["measured"], "42.0")
            self.assertTrue(all(row["measured"] == "" for row in rows[1:]))
            self.assertIn("1/12", (root / "table1.md").read_text())
            write_json(case / "score.json", {**result, "samples": 1})
            with self.assertRaises(ValueError):
                report(root)


if __name__ == "__main__":
    unittest.main()
