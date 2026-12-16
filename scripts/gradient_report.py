"""Render aggregate recursive gradient measurements for an operator or reviewer."""

import argparse
import json
from pathlib import Path

CASES = ("warmup", "only1", "only2", "mean2", "only3", "only4", "only5", "mean5")
GROUPS = ("encoder", "fstmm", "dgg", "fgdb", "up", "output", "common")
LEVELS = ("fgdb1", "fgdb2", "fgdb3", "up1", "up2", "up3")


def number(v):
    return "–" if v is None else f"{v:.4g}"


def table(title, headers, data):
    lines = [f"## {title}", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in data:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def coverage(s):
    return f"{100 * s['nonzero'] / s['elements']:.2f}/{100 * s['above_eps'] / s['elements']:.2f}"


def summarize(folder):
    def read(key):
        return json.loads((folder / f"{key}.json").read_text())

    metadata = read("metadata")
    rows = {}
    normalization = []
    slopes = []
    for label, stem in (
        ("L", "original_local_stats"),
        ("Q", "original_qco_v1"),
        ("A", "aligned_qco_v1"),
    ):
        r = read(stem)
        rows[label + " replay"] = r
        slopes.append([label + " replay", *[number(v["min_tanh_slope"]) for v in r["saturation"]]])
        for name, values in r["normalization"].items():
            normalization.append(
                [
                    label + " " + name,
                    *[number(v["in"] / v["out"] if v["out"] else None) for v in values],
                ]
            )
    for label, mode in (("L", "local_stats"), ("Q", "qco_v1")):
        data = read("paired_" + mode)
        slopes.append(
            [label + " paired", *[number(v["min_tanh_slope"]) for v in data["saturation"]]]
        )
        for case in CASES:
            rows[label + " " + case] = data[case]
    signals, ratios, params, levels, counts, active, issues = [], [], [], [], [], [], []
    for case, r in rows.items():
        p = r["parameters"]
        adj = r["signals"]
        signals.append(
            [case, number(r["loss"]), *[number(s["l2"]) for s in adj], *(["–"] * (6 - len(adj)))]
        )
        ratios.append([case, *map(number, r["earlier_over_later"]), *(["–"] * (6 - len(adj)))])
        params.append([case, *[number(p[k]["l2"]) for k in GROUPS]])
        levels.append([case, *[number(p[k]["l2"]) for k in LEVELS]])
        active.append([case, *[coverage(p[k]) for k in GROUPS]])
        # Disjoint sets. Exclude optional conditioning from backbone coverage.
        core = [p["common"], p["fstmm"]]
        counts.append(
            [
                case,
                *[
                    sum(s[k] for s in group)
                    for group in [adj, core]
                    for k in ["elements", "nonfinite"]
                ],
                sum(s["zero_tensors"] for s in core),
                sum(s["tensors"] for s in core),
            ]
        )
        if any(s["nonfinite"] for s in [*adj, *p.values()]):
            issues.append(case + " nonfinite")
        if any(not s["nonzero"] for s in adj):
            issues.append(case + " missing signal")
        if any(s["zero_tensors"] for s in core):
            issues.append(case + " zero core parameter tensor")
        for k in (*GROUPS, *LEVELS):
            if not p[k]["nonzero"] or ("replay" not in case and not p[k]["above_eps"]):
                issues.append(case + " inactive " + k)
    stages = ["Case", "1", "2", "3", "4", "5"]
    parts = [
        "# Recursive gradient measurements",
        f"Device {metadata['environment']['device']}, seed {metadata['seed']}, FP32. L = local_stats, Q = qco_v1, A = qco_v1 with the legacy model's common initialization. A dash marks an inapplicable or undefined entry.",
        "Replay uses the original final squared-output loss. Paired rows use one training sequence. Warmup is single-stage content. Only k uses the loss at k alone. Mean k averages losses 1 through k, including live previous-image pose negatives.",
        table(
            "Output gradient L2", ["Case", "Loss", "Input", "Y1", "Y2", "Y3", "Y4", "Y5"], signals
        ),
        table(
            "Earlier over later output gradient norm",
            ["Case", "X/Y1", "Y1/Y2", "Y2/Y3", "Y3/Y4", "Y4/Y5"],
            ratios,
        ),
        table("Shared parameter gradient L2", ["Case", *GROUPS], params),
        table("Decoder breakdown by level", ["Case", *LEVELS], levels),
        table(
            "Mean supervision over last-only parameter norm",
            ["Case", *GROUPS],
            [
                [key, *[number(r["mean_over_last"][k]) for k in GROUPS]]
                for key, r in rows.items()
                if "mean_over_last" in r
            ],
        ),
        table(
            "Counts",
            [
                "Case",
                "Signal elements",
                "Nonfinite",
                "Core elements",
                "Nonfinite",
                "Zero core tensors",
                "Core tensors",
            ],
            counts,
        ),
        "Finite counts equal elements minus nonfinite. Signals include the input and applicable outputs. Core combines common and FSTMM. Common includes encoder, DGG, FGDB, up and RGB head. Up includes residual groups and upsamplers. Conditioning is excluded.",
        table("Element coverage in percent", ["Case", *GROUPS], active),
        "Each cell gives percent nonzero / percent with absolute gradient above Adam epsilon (1e-8) before accumulation. This describes scale only. It cannot establish convergence.",
        table("Minimum tanh derivative by stage", stages, slopes),
        table("GroupNorm input over output gradient norm", stages, normalization),
        "Screen flags — "
        + (", ".join(issues) or "none. Manual review of coverage and ratios is still required."),
    ]
    return "\n\n".join(parts) + "\n", issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    text, flags = summarize(args.folder)
    (args.folder / "summary.md").write_text(text, encoding="utf8")
    print(args.folder / "summary.md")
    if flags:
        raise SystemExit("Hold qualification. Review the screen flags in summary.md.")
