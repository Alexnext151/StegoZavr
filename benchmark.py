"""Compare sequential and multiprocessing batch throughput.

Example (PowerShell):
  python benchmark.py --input "D:\\Kodak_Dataset" --message "StegoZavr test" --workers 1,4,6,8,12
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stegozavr_lab.batch import run_batch


def parse_args():
    parser = argparse.ArgumentParser(description="StegoZavr CPU scaling benchmark")
    parser.add_argument("--input", required=True, help="Folder with test images")
    parser.add_argument("--message", default="StegoZavr benchmark", help="Watermark payload")
    parser.add_argument("--strength", type=float, default=18.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", default="1,4,6,8,12",
                        help="Comma-separated process counts, e.g. 1,4,6,8,12")
    parser.add_argument("--output", default="StegoZavr_benchmark",
                        help="Output directory for reports, CSV and chart")
    return parser.parse_args()


def main():
    args = parse_args()
    worker_counts = sorted({max(1, int(x.strip())) for x in args.workers.split(",") if x.strip()})
    if not worker_counts:
        raise SystemExit("No worker counts specified")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []

    for workers in worker_counts:
        print(f"\n=== Benchmark: {workers} worker(s) ===", flush=True)
        report = output / f"batch_report_{workers}_workers.txt"
        result = run_batch(args.input, report, args.message, strength=args.strength,
                           seed=args.seed, max_workers=workers,
                           progress_callback=lambda done, total, label: print(
                               f"\r{done}/{total}: {label}", end="", flush=True))
        print()
        rows.append({
            "requested_workers": workers,
            "actual_workers": result["max_workers"],
            "total_tests": result["total"],
            "successes": result["successes"],
            "failures": result["failures"],
            "elapsed_seconds": round(result["elapsed_s"], 6),
            "tests_per_second": round(result["tests_per_second"], 6),
            "speedup_vs_1_worker": "",
        })
        print(f"{result['elapsed_s']:.2f} s; {result['tests_per_second']:.2f} tests/s; "
              f"report: {result['report_path']}")

    baseline = next((r["elapsed_seconds"] for r in rows if r["actual_workers"] == 1), None)
    if baseline:
        for row in rows:
            row["speedup_vs_1_worker"] = round(baseline / row["elapsed_seconds"], 4) if row["elapsed_seconds"] else ""

    csv_path = output / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = [r["actual_workers"] for r in rows]
        y = [r["elapsed_seconds"] for r in rows]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x, y, marker="o")
        ax.set_title("StegoZavr: время пакетного испытания")
        ax.set_xlabel("Рабочие процессы")
        ax.set_ylabel("Время, с")
        ax.grid(True)
        fig.tight_layout()
        chart_path = output / "benchmark_time.png"
        fig.savefig(chart_path, dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        speed = [r["tests_per_second"] for r in rows]
        ax.plot(x, speed, marker="o")
        ax.set_title("StegoZavr: пропускная способность")
        ax.set_xlabel("Рабочие процессы")
        ax.set_ylabel("Испытаний в секунду")
        ax.grid(True)
        fig.tight_layout()
        throughput_path = output / "benchmark_throughput.png"
        fig.savefig(throughput_path, dpi=150)
        plt.close(fig)
    except ImportError:
        chart_path = throughput_path = None
        print("matplotlib is not installed; chart generation skipped")

    print(f"\nCSV: {csv_path}")
    if chart_path:
        print(f"Charts: {chart_path}, {throughput_path}")


if __name__ == "__main__":
    main()
