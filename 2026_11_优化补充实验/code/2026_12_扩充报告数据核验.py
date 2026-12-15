# -*- coding: utf-8 -*-
"""Rebuild tuning and epoch-level training summaries from raw JSONL logs.

This script does not train models or touch test predictions. It checks the
validation-only selection discipline and writes tables used by the expanded
course report. Paths are relative to this project; MUON_SOURCE_ROOT can
override the original AdamW/Muon project location.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import json
import math
import os
import statistics

ROOT = Path(__file__).resolve().parents[1]
_source_candidates = [
    ROOT.parent / "2026_10_Muon知识QA优化大作业",
    ROOT.parent.parent / "2026_10_Muon知识QA优化大作业",
]
_source_default = next((p for p in _source_candidates if p.is_dir()), _source_candidates[-1])
SOURCE = Path(os.environ.get("MUON_SOURCE_ROOT", str(_source_default))).resolve()
RESULTS = ROOT / "results"
METHODS = ("adamw", "muon", "sgd")
SEEDS = (17, 29, 43)
EXPECTED_LR = {
    "adamw": (1e-5, 3e-5, 1e-4),
    "muon": (2e-4, 1e-3, 5e-3),
    "sgd": (0.01, 0.1, 1.0),
}
EXPECTED_SELECTED = {"adamw": 1e-4, "muon": 5e-3, "sgd": 0.1}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def close(a, b, tol=1e-10):
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)


def source_for(method):
    return SOURCE if method in ("adamw", "muon") else ROOT


def main():
    assert SOURCE.is_dir(), f"Original project not found: {SOURCE}"
    tuning = []
    selected = {}
    baseline_records = []
    for method in METHODS:
        runs = []
        for index in range(3):
            name = f"tune_{method}_{index}"
            folder = source_for(method) / "results" / name
            config = read(folder / "config.json")
            summary = read(folder / "summary.json")
            events = read_jsonl(folder / "metrics.jsonl")
            validations = [e for e in events if e.get("event") == "validation"]
            assert summary["status"] == "complete"
            assert config["phase"] == "tune" and config["command"] in ("sweep", "train")
            assert config["seed"] == 0 and config["epochs"] == 2
            assert config["test_used"] is False and summary["test_evaluated"] is False
            assert summary["steps"] == 156 and len(validations) == 2
            assert [v["epoch"] for v in validations] == [1, 2]
            assert all(v["count"] == 500 for v in validations)
            assert close(config["lr"], EXPECTED_LR[method][index])
            best = min(validations, key=lambda e: (e["answer_nll"], e["epoch"]))
            assert best["epoch"] == summary["best_validation"]["epoch"]
            assert close(best["answer_nll"], summary["best_validation"]["answer_nll"])
            assert close(best["accuracy"], summary["best_validation"]["accuracy"])
            assert close(validations[-1]["answer_nll"], summary["last_validation"]["answer_nll"])
            row = {
                "method": method,
                "run": name,
                "lr": config["lr"],
                "seed": 0,
                "steps": summary["steps"],
                "epoch1_validation_nll": validations[0]["answer_nll"],
                "epoch1_validation_accuracy": validations[0]["accuracy"],
                "epoch2_validation_nll": validations[1]["answer_nll"],
                "epoch2_validation_accuracy": validations[1]["accuracy"],
                "best_epoch": best["epoch"],
                "best_validation_nll": best["answer_nll"],
                "accuracy_at_best_nll": best["accuracy"],
                "test_used": False,
            }
            runs.append(row)
            tuning.append(row)
            baseline_records.append(summary["baseline_validation"])
        chosen = min(runs, key=lambda r: (r["best_validation_nll"], r["best_epoch"], r["lr"]))
        assert close(chosen["lr"], EXPECTED_SELECTED[method])
        selected[method] = chosen["lr"]
        for row in runs:
            row["selected"] = row is chosen

    final_runs = []
    for method in METHODS:
        for seed in SEEDS:
            name = f"final_{method}_seed{seed}"
            folder = source_for(method) / "results" / name
            config = read(folder / "config.json")
            summary = read(folder / "summary.json")
            events = read_jsonl(folder / "metrics.jsonl")
            train = [e for e in events if e.get("event") == "train"]
            validations = [e for e in events if e.get("event") == "validation"]
            assert summary["status"] == "complete" and summary["steps"] == 390
            assert config["phase"] == "final" and config["seed"] == seed
            assert config["epochs"] == 5 and config["test_used"] is False
            assert close(config["lr"], selected[method])
            assert len(train) == 390 and len(validations) == 5
            assert [v["epoch"] for v in validations] == [1, 2, 3, 4, 5]
            assert all(v["count"] == 500 for v in validations)
            sums = {epoch: 0.0 for epoch in range(1, 6)}
            counts = {epoch: 0 for epoch in range(1, 6)}
            previous = 0
            for event in train:
                batch_count = event["examples_seen"] - previous
                previous = event["examples_seen"]
                assert batch_count > 0
                epoch = event["epoch"]
                sums[epoch] += batch_count * event["answer_nll"]
                counts[epoch] += batch_count
            assert counts == {epoch: 4957 for epoch in range(1, 6)}
            train_nll = [sums[epoch] / counts[epoch] for epoch in range(1, 6)]
            validation_nll = [v["answer_nll"] for v in validations]
            best_index = min(range(5), key=lambda i: (validation_nll[i], i + 1))
            assert best_index + 1 == summary["best_validation"]["epoch"]
            assert close(validation_nll[best_index], summary["best_validation"]["answer_nll"])
            assert close(validation_nll[-1], summary["last_validation"]["answer_nll"])
            clipped = sum(e["grad_norm_before_clip"] > 1.0 for e in train) / len(train)
            final_runs.append({
                "method": method,
                "run": name,
                "seed": seed,
                "lr": config["lr"],
                "train_nll_by_epoch": train_nll,
                "validation_nll_by_epoch": validation_nll,
                "best_epoch": best_index + 1,
                "best_validation_nll": validation_nll[best_index],
                "last_validation_nll": validation_nll[-1],
                "validation_rebound_last_minus_best": validation_nll[-1] - validation_nll[best_index],
                "clipped_fraction": clipped,
            })
            baseline_records.append(summary["baseline_validation"])

    # Every tuning and formal run must report exactly the same untouched-model baseline.
    assert all(close(x["count"], 500) for x in baseline_records)
    assert all(close(x["accuracy"], baseline_records[0]["accuracy"]) for x in baseline_records)
    assert all(close(x["answer_nll"], baseline_records[0]["answer_nll"]) for x in baseline_records)

    aggregates = {}
    for method in METHODS:
        subset = [r for r in final_runs if r["method"] == method]
        assert len(subset) == 3
        aggregates[method] = {
            "runs": 3,
            "selected_lr": selected[method],
            "best_epochs": [r["best_epoch"] for r in subset],
            "mean_train_nll_epoch1": statistics.mean(r["train_nll_by_epoch"][0] for r in subset),
            "mean_train_nll_epoch5": statistics.mean(r["train_nll_by_epoch"][4] for r in subset),
            "mean_best_validation_nll": statistics.mean(r["best_validation_nll"] for r in subset),
            "mean_last_validation_nll": statistics.mean(r["last_validation_nll"] for r in subset),
            "mean_validation_rebound_last_minus_best": statistics.mean(r["validation_rebound_last_minus_best"] for r in subset),
            "mean_clipped_fraction": statistics.mean(r["clipped_fraction"] for r in subset),
        }

    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    report = {
        "checked_at": now,
        "status": "passed",
        "source_project": SOURCE.name,
        "tuning_runs": len(tuning),
        "formal_training_runs": len(final_runs),
        "tuning_selection": "minimum validation answer NLL; seed 0; two epochs; test unused",
        "selected_learning_rates": selected,
        "baseline_validation": baseline_records[0],
        "baseline_identical_across_18_runs": True,
        "tuning": tuning,
        "formal_runs": final_runs,
        "aggregates": aggregates,
        "notes": [
            "Online training NLL is weighted by the number of examples in each processed batch.",
            "Validation NLL is evaluated on the full 500-question validation split after each epoch.",
            "Last-minus-best validation NLL is a descriptive rebound measure, not a confidence interval.",
            "Clipping counts use grad_norm_before_clip > 1.0; clipping frequency does not identify causality.",
            "No test prediction is read or used by this script.",
        ],
    }
    output_json = RESULTS / "2026_12_调参与训练过程复核.json"
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    tuning_csv = RESULTS / "2026_12_调参结果复核.csv"
    fields = [
        "method", "run", "lr", "seed", "steps", "epoch1_validation_nll",
        "epoch1_validation_accuracy", "epoch2_validation_nll",
        "epoch2_validation_accuracy", "best_epoch", "best_validation_nll",
        "accuracy_at_best_nll", "selected", "test_used",
    ]
    with tuning_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(tuning)

    training_csv = RESULTS / "2026_12_训练过程复核.csv"
    fields = ["method", "run", "seed", "lr", "best_epoch", "best_validation_nll", "last_validation_nll", "validation_rebound_last_minus_best", "clipped_fraction"]
    with training_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in final_runs:
            writer.writerow(row)

    print(json.dumps({
        "status": report["status"],
        "tuning_runs": len(tuning),
        "formal_training_runs": len(final_runs),
        "baseline": report["baseline_validation"],
        "selected_learning_rates": selected,
        "aggregates": aggregates,
        "outputs": [str(output_json.relative_to(ROOT)), str(tuning_csv.relative_to(ROOT)), str(training_csv.relative_to(ROOT))],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()



