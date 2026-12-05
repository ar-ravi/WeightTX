"""Render empirical accuracy and retention figures from run records."""

import json
from pathlib import Path


def plot(records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    runs = {}
    for file in sorted(Path(records).glob("*.json")):
        payload = json.loads(file.read_text())
        for row in payload.get("runs", [payload]):
            metrics = row.get("metrics")
            if metrics and "val" in metrics:
                runs[row["run_id"]] = row
    if not runs:
        raise ValueError("No evaluated runs found")
    for filename, x, y, xlabel, ylabel in (
        ("fpe_vs_accuracy.png", lambda r: r["budget"]["fpe_spent"], lambda r: r["metrics"]["val"]["acc_cand"],
         "Student forward-pass equivalents", "Validation accuracy"),
        ("retention_pareto.png", lambda r: r["metrics"]["retention"]["delta"], lambda r: r["metrics"]["val"]["delta"],
         "HumanEval retention change", "GSM8K validation change"),
    ):
        fig, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
        points = [(x(r), y(r), r) for r in runs.values()]
        for a, b, row in points:
            axis.scatter(a, b, facecolors="none" if not row["accepted"] else "#126875", edgecolors="#126875")
            axis.annotate(row["method"], (a, b), xytext=(5, 5), textcoords="offset points", fontsize=8)
        if filename == "retention_pareto.png":
            frontier = sorted((a, b) for a, b, _ in points if not any(
                c >= a and d >= b and (c > a or d > b) for c, d, _ in points
            ))
            axis.plot(*zip(*frontier), color="#126875", alpha=0.4)
            axis.axvline(0, color="0.7", linewidth=1)
            axis.axhline(0, color="0.7", linewidth=1)
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=0.2)
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
