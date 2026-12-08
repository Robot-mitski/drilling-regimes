"""Запустить анализ и заново построить результаты, таблицы и рисунки."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src import plots
from src.features import BASE, EXTRA, VELOCITIES, prepare, build_features
from src.model import distances, assign, diagnostics

ROOT = Path(__file__).resolve().parent

def run(input_file, out):
    if not input_file.is_file():
        raise FileNotFoundError(f"Поместите файл организаторов в {input_file} или задайте --input.")
    frame = pd.read_excel(input_file, engine="openpyxl")
    data, signals, blocks, invalid, gaps = prepare(frame)
    features, weights, clean = build_features(signals, blocks)
    results, figures = out / "results", out / "figures"
    for folder in [results, figures]:
        folder.mkdir(parents=True, exist_ok=True)
    invalid.to_csv(results / "invalid_cells.csv")
    gaps.rename("gap_seconds").to_csv(results / "time_gaps.csv")

    variants = {"base": BASE, "without_velocities": [c for c in BASE if c not in VELOCITIES],
                "without_pressure": [c for c in BASE if c != "ManifoldPressure"],
                "with_rolling": BASE + EXTRA}
    metrics, windows = [], []
    for name, columns in variants.items():
        costs = distances(features, columns, weights)
        labels = assign(costs, blocks, weights, 20)
        if name == "base":
            main = labels
            for window in (0, 20, 40):
                filtered = main if window == 20 else assign(costs, blocks, weights, window)
                windows.append({"window_seconds": window, **diagnostics(filtered, blocks)})
        if name == "without_velocities":
            pd.crosstab(main.rename("base"), labels.rename("without_velocities")).to_csv(
                results / "movement_overlap.csv")
        metrics.append({"variant": name, "n_features": len(columns), **diagnostics(labels, blocks),
                        "ari_vs_base": adjusted_rand_score(main, labels)})

    output = pd.DataFrame({"ID": data.ID, "class": data.Time.map(main)})
    if output["class"].isna().any() or output["class"].nunique() != 9:
        raise ValueError("Для каждого ID нужна одна из девяти меток.")
    output.sort_values("ID").to_csv(results / "labels.csv", index=False)
    matrix = features[BASE].corr(method="spearman")
    medians = features[BASE].groupby(main).median()
    summary = pd.DataFrame(metrics)
    matrix.to_csv(results / "spearman.csv")
    medians.to_csv(results / "class_profiles.csv")
    output["class"].value_counts().sort_index().rename("n_ids").to_csv(results / "class_sizes.csv")
    pd.DataFrame(windows).to_csv(results / "smoothing.csv", index=False)
    summary.to_csv(results / "feature_experiments.csv", index=False)
    plots.correlations(matrix, figures / "feature_correlations.png")
    plots.profiles(medians, figures / "class_profiles.png")
    plots.motion_example(clean, features, main, blocks, figures / "motion_example.png")
    plots.variants(summary, figures / "feature_experiments.png")
    print(f"{len(output)} ID, {len(main)} отметок времени, {blocks.nunique()} блока.")
    print(summary.round(4).to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/hakhathon_data.xlsx")
    parser.add_argument("--out", type=Path, default=ROOT, help="Каталог для results/ и figures/")
    args = parser.parse_args()
    run(args.input, args.out)
