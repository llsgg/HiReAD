"""Aggregate the four paper-metric experiment stages into CSV/Markdown tables."""

from __future__ import annotations

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parent
SUBSPACE = PROJECT.parent / "SubspaceAD"
OUTPUT_DIR = PROJECT / "logs" / "paper_metrics"
RUN_PATTERN = re.compile(r"^(mvtec|visa)_k([124])_s([027])\.log$")
MEAN_PATTERN = re.compile(
    r"^Mean\s+"
    r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+"
    r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)"
)
METRICS = (
    "I-AUROC",
    "I-AP",
    "I-F1max",
    "P-AUROC",
    "P-AP",
    "P-F1max",
    "AU-PRO",
)
METHOD_ORDER = (
    "Base",
    "Multi-Diff",
    "Multi-Diff + HRS",
    "SubspaceAD-B/448",
)
STAGES = {
    "Base": PROJECT / "logs" / "paper_metrics" / "stage3_no_hrs_no_md",
    "Multi-Diff": PROJECT / "logs" / "paper_metrics" / "stage2_no_hrs",
    "Multi-Diff + HRS": PROJECT / "logs" / "paper_metrics" / "stage1_final",
}


def parse_ours():
    rows = []
    for method, directory in STAGES.items():
        for log_path in sorted(directory.glob("*.log")):
            match = RUN_PATTERN.match(log_path.name)
            if match is None:
                continue
            dataset, shot, seed = match.groups()
            mean_match = None
            for line in log_path.read_text(errors="replace").splitlines():
                candidate = MEAN_PATTERN.match(line)
                if candidate is not None:
                    mean_match = candidate
            if mean_match is None:
                raise RuntimeError(f"missing Mean line: {log_path}")
            values = [float(value) for value in mean_match.groups()]
            rows.append(make_row(method, dataset, shot, seed, values, log_path))
    return rows


def parse_subspacead():
    rows = []
    root = SUBSPACE / "results_paper_metrics" / "stage4_b448"
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        match = re.match(r"^(mvtec|visa)_k([124])_s([027])$", run_dir.name)
        if match is None:
            continue
        dataset, shot, seed = match.groups()
        csv_paths = list(run_dir.glob("*/benchmark_results.csv"))
        if len(csv_paths) != 1:
            raise RuntimeError(f"expected one result CSV under {run_dir}, got {csv_paths}")
        with csv_paths[0].open(newline="") as handle:
            result_rows = list(csv.DictReader(handle))
        average = next((row for row in result_rows if row["Category"] == "Average"), None)
        if average is None:
            raise RuntimeError(f"missing Average row: {csv_paths[0]}")
        values = [
            100.0 * float(average["Image AUROC"]),
            100.0 * float(average["Image AUPR"]),
            100.0 * float(average["Image F1-max"]),
            100.0 * float(average["Pixel AUROC"]),
            100.0 * float(average["Pixel AUPR"]),
            100.0 * float(average["Pixel F1-max"]),
            100.0 * float(average["AU-PRO"]),
        ]
        rows.append(
            make_row(
                "SubspaceAD-B/448", dataset, shot, seed, values, csv_paths[0]
            )
        )
    return rows


def make_row(method, dataset, shot, seed, values, source):
    row = {
        "method": method,
        "dataset": dataset,
        "shot": int(shot),
        "seed": int(seed),
        "source": str(source),
    }
    row.update(dict(zip(METRICS, values)))
    return row


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["dataset"], row["shot"])].append(row)

    summary = []
    for key, group in grouped.items():
        seeds = sorted(row["seed"] for row in group)
        if seeds != [0, 2, 7]:
            raise RuntimeError(f"expected seeds [0, 2, 7] for {key}, got {seeds}")
        item = {"method": key[0], "dataset": key[1], "shot": key[2], "n": 3}
        for metric in METRICS:
            values = [row[metric] for row in group]
            item[f"{metric}_mean"] = statistics.fmean(values)
            item[f"{metric}_std"] = statistics.pstdev(values)
        summary.append(item)
    expected_groups = len(METHOD_ORDER) * 2 * 3
    if len(summary) != expected_groups:
        raise RuntimeError(f"expected {expected_groups} aggregate groups, got {len(summary)}")
    return summary


def write_csv(rows, path, fieldnames):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(summary, path):
    lookup = {
        (row["method"], row["dataset"], row["shot"]): row for row in summary
    }
    lines = [
        "# Paper metrics: 3-seed results",
        "",
        "Seeds are 0/2/7. Entries are macro class mean, reported as mean ± population standard deviation across three seeds.",
        "All values are percentages. AU-PRO integrates PRO over FPR ≤ 0.3. F1-max follows AnomalyDINO's maximum over the precision-recall curve.",
        "",
    ]
    for dataset in ("mvtec", "visa"):
        lines.extend([f"## {dataset}", ""])
        for shot in (1, 2, 4):
            lines.extend(
                [
                    f"### {shot}-shot",
                    "",
                    "| Method | " + " | ".join(METRICS) + " |",
                    "|---|" + "|".join(["---:"] * len(METRICS)) + "|",
                ]
            )
            for method in METHOD_ORDER:
                row = lookup[(method, dataset, shot)]
                values = [
                    f"{row[f'{metric}_mean']:.2f} ± {row[f'{metric}_std']:.2f}"
                    for metric in METRICS
                ]
                lines.append(f"| {method} | " + " | ".join(values) + " |")
            lines.append("")

    lines.extend(["## Ablation deltas (3-seed means)", ""])
    for dataset in ("mvtec", "visa"):
        lines.extend(
            [
                f"### {dataset}",
                "",
                "| Shot | Added component | " + " | ".join(METRICS) + " |",
                "|---:|---|" + "|".join(["---:"] * len(METRICS)) + "|",
            ]
        )
        for shot in (1, 2, 4):
            comparisons = (
                ("Multi-Diff", "Base", "+ Multi-Diff"),
                ("Multi-Diff + HRS", "Multi-Diff", "+ HRS"),
            )
            for upper, lower, label in comparisons:
                upper_row = lookup[(upper, dataset, shot)]
                lower_row = lookup[(lower, dataset, shot)]
                deltas = [
                    upper_row[f"{metric}_mean"] - lower_row[f"{metric}_mean"]
                    for metric in METRICS
                ]
                lines.append(
                    f"| {shot} | {label} | "
                    + " | ".join(f"{value:+.2f}" for value in deltas)
                    + " |"
                )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_rows = parse_ours() + parse_subspacead()
    raw_rows.sort(
        key=lambda row: (
            METHOD_ORDER.index(row["method"]),
            row["dataset"],
            row["shot"],
            row["seed"],
        )
    )
    if len(raw_rows) != 72:
        raise RuntimeError(f"expected 72 raw runs, got {len(raw_rows)}")
    summary = aggregate(raw_rows)
    summary.sort(
        key=lambda row: (
            METHOD_ORDER.index(row["method"]), row["dataset"], row["shot"]
        )
    )

    raw_fields = ["method", "dataset", "shot", "seed", *METRICS, "source"]
    summary_fields = ["method", "dataset", "shot", "n"] + [
        suffix for metric in METRICS for suffix in (f"{metric}_mean", f"{metric}_std")
    ]
    write_csv(raw_rows, OUTPUT_DIR / "paper_metrics_raw.csv", raw_fields)
    write_csv(summary, OUTPUT_DIR / "paper_metrics_3seed_summary.csv", summary_fields)
    write_markdown(summary, PROJECT / "PAPER_METRICS_RESULTS.md")
    print(f"Validated {len(raw_rows)} runs and {len(summary)} 3-seed groups.")


if __name__ == "__main__":
    main()
