import json
import sys
from pathlib import Path

import pytest
from test_pipeline import manifest

from mstg.__main__ import arguments, check, main
from mstg.config import load
from mstg.training import benchmark


def test_operator_defaults_and_restrictions(monkeypatch):
    parser = arguments()
    common = [
        "--profile",
        "available472",
        "--texture",
        "qco_v1",
        "--fgdb",
        "equation5",
        "--approved-manifest",
        "digest",
        "--data",
        "approved",
        "--out",
        "run",
    ]
    for action in ("verify-data", "evaluate", "benchmark", "run", "pilot"):
        args = [action, *common, "--require-a4000"]
        if action == "pilot":
            args.extend(
                [
                    "--windows",
                    "100",
                    "--pilot-phase",
                    "single",
                    "--scratch",
                    "--diagnostic-every",
                    "50",
                    "--validation-subjects",
                    "3",
                ]
            )
        if action == "run":
            args += ["--resume", "--authorize-training"]
        assert parser.parse_args(args).action == action
    for args in (
        ["pilot", *common],
        ["run", *common, "--authorize-training", "--windows", "1"],
        ["benchmark", "--pilot-phase", "single"],
    ):
        monkeypatch.setattr(sys, "argv", ["mstg", *args])
        with pytest.raises(SystemExit):
            main()
    for args in (
        ["run", *common],
        ["phase", "--profile", "fixture8", "--authorize-training", "--approved-manifest", "x"],
    ):
        monkeypatch.setattr(sys, "argv", ["mstg", *args])
        with pytest.raises(ValueError):
            main()


def test_benchmark_outputs(tmp_path):
    cfg = load(Path("configs/smoke.yaml"))
    assert check(cfg) == {}
    benchmark(cfg, manifest(tmp_path), tmp_path, steps=1)
    report = json.loads((tmp_path / "benchmark-1.json").read_text())
    assert report["measured_attempts"] == report["warmup_attempts"] == 1
    assert report["successful_updates"] == {"G": 1, "D": 1}
    assert report["stage_counts"][4] > 0 and not (tmp_path / "checkpoints").exists()
