"""Verify saved predictions, summarize paired results and render the figures."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties

from run_experiment import CALIBRATION, ROOT, SEEDS, digest, scores

MODELS = ("Logistic", "XGBoost", "LightGBM", "TabPFN")
METHODS = ("raw", "logistic", "shrinkage")
MODEL_NAMES = dict(zip(MODELS, ("逻辑回归", "XGBoost", "LightGBM", "TabPFN")))
METHOD_NAMES = dict(zip(METHODS, ("原始概率", "常规校准", "收缩校准")))
METRIC_NAMES = ("brier", "log_loss", "mean_probability", "calibration_bias", "roc_auc", "average_precision")
BINS = np.array([0., .02, .04, .06, .08, .12, .20, 1.000001])
COLORS = dict(zip(METHODS, ("#64748b", "#aa473c", "#16687b")))


def load_verified(directory):
    split_path = ROOT / "data" / "split_ids.csv"
    split = pd.read_csv(split_path)
    ids = split.loc[split.role.eq("test"), "IDpol"].to_numpy()
    data = pd.read_csv(ROOT / "data" / "freMTPL2freq_annual.csv", index_col="IDpol")
    labels = data.loc[ids, "ClaimNb"].gt(0).astype(int).to_numpy()
    metrics, tables, tuning, times = [], {}, {}, {}
    for seed in SEEDS:
        model_file = directory / f"seed_{seed}.json"
        pred_file = directory / f"seed_{seed}_probabilities.csv.gz"
        record = json.loads(model_file.read_text(encoding="utf-8"))
        if record["predictions_sha256"] != digest(pred_file) or record["code_sha256"] != digest(ROOT / "run_experiment.py"):
            raise ValueError(f"Seed {seed} file or code hash mismatch.")
        table = pd.read_csv(pred_file)
        if not np.array_equal(table["IDpol"], ids) or not np.array_equal(table["is_claim"], labels):
            raise ValueError(f"Seed {seed} predictions and policy labels are misaligned.")
        seen = set()
        for row in record["metrics"]:
            name, n, method = row["model"], row["size"], row["method"]
            key = (name, n, method)
            column = f"{name}_raw" if method == "raw" else f"{name}_{method}_{n}"
            yhat = table[column].to_numpy()
            if not np.isfinite(yhat).all() or ((yhat < 0) | (yhat > 1)).any():
                raise ValueError(f"Invalid probabilities at {seed}, {column}.")
            reconstructed = scores(labels, yhat)
            # CSV saves twelve significant digits, so ranking scores can differ
            # if probabilities that differed below those digits now tie.
            for metric in (k for k in METRIC_NAMES if k not in ("roc_auc", "average_precision")):
                if not np.isclose(reconstructed[metric], row[metric], rtol=0., atol=1e-10):
                    raise ValueError(f"Seed {seed} metric {metric} failed independent recomputation.")
            if key in seen:
                raise ValueError(f"Duplicate metric row, seed {seed}, {key}.")
            seen.add(key)
            metrics.append(row)
        expected = {(model, n, method) for model in MODELS for n, _ in CALIBRATION for method in METHODS}
        if seen != expected:
            raise ValueError(f"Seed {seed} is missing planned comparisons.")
        tables[seed] = table
        tuning[str(seed)], times[str(seed)] = record["parameters"], record["seconds"]
    return pd.DataFrame(metrics), tables, tuning, times, labels


def aggregate(metrics, tables, labels):
    summary = metrics.groupby(["model", "size", "method"])[list(METRIC_NAMES)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    wide = metrics.pivot(index=["seed", "model", "size"], columns="method", values="brier")
    paired = pd.DataFrame(
        {
            "shrink_minus_logistic": wide["shrinkage"] - wide["logistic"],
            "shrink_minus_raw": wide["shrinkage"] - wide["raw"],
            "logistic_minus_raw": wide["logistic"] - wide["raw"],
        }
    )
    calibration = []
    high_risk = []
    for seed, table in tables.items():
        for model in MODELS:
            raw = table[f"{model}_raw"].to_numpy()
            high = raw >= .10
            for method in METHODS:
                p = raw if method == "raw" else table[f"{model}_{method}_150"].to_numpy()
                high_risk.append(
                    dict(
                        seed=seed, model=model, method=method, count=int(high.sum()),
                        predicted=float(p[high].mean()) if high.any() else np.nan,
                        observed=float(labels[high].mean()) if high.any() else np.nan,
                    )
                )
                bins = np.searchsorted(BINS, p, side="right") - 1
                for band in range(len(BINS) - 1):
                    selected = bins == band
                    n = int(selected.sum())
                    if n:
                        calibration.append(
                            dict(
                                seed=seed, model=model, method=method, band=band,
                                lower=BINS[band], upper=min(1., BINS[band + 1]), count=n,
                                events=int(labels[selected].sum()), probability_sum=float(p[selected].sum()),
                            )
                        )
    return summary.reset_index(), paired.reset_index(), pd.DataFrame(calibration), pd.DataFrame(high_risk)


def set_font():
    font_file = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    if font_file.is_file():
        from matplotlib import font_manager
        font_manager.fontManager.addfont(font_file)
        plt.rcParams["font.family"] = FontProperties(fname=font_file).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False


def plot_deltas(paired, figures):
    set_font()
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.2), sharex=True)
    for model, ax in zip(MODELS, axes.flat):
        subset = paired[paired.model.eq(model)]
        ax.axhline(0, color="#566270", linewidth=.8)
        for seed in SEEDS:
            selected = subset[subset.seed.eq(seed)].sort_values("size")
            ax.scatter(selected["size"], selected["shrink_minus_logistic"] * 1e4,
                       s=17, color="#91b3b8", alpha=.75)
        mean = subset.groupby("size")["shrink_minus_logistic"].mean()
        ax.plot(mean.index, mean * 1e4, "o-", color="#16687b", linewidth=1.6, label="五轮均值")
        ax.set_title(MODEL_NAMES[model])
        ax.grid(axis="y", alpha=.20)
        ax.set_xticks([n for n, _ in CALIBRATION])
    for axis in axes[1]:
        axis.set_xlabel("校准集保单数")
    for axis in axes[:, 0]:
        axis.set_ylabel("配对 Brier 差 × 10⁴")
    axes[0, 0].legend(frameon=False, loc="best", fontsize=8)
    fig.tight_layout(pad=1.1)
    fig.savefig(figures / "brier_delta.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_reliability(calibration, figures):
    # Display a single repeat to avoid treating repeated predictions for the same policies as independent.
    sample = calibration[calibration.seed.eq(41)].copy()
    sample["predicted"] = sample["probability_sum"] / sample["count"]
    sample["observed"] = sample["events"] / sample["count"]
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), sharex=True, sharey=True)
    ceiling = max(.16, float(sample[["predicted", "observed"]].to_numpy().max()) * 1.07)
    for model, ax in zip(MODELS, axes.flat):
        ax.plot([0, ceiling], [0, ceiling], "--", color="#7b8794", linewidth=.8)
        for method in METHODS:
            s = sample[sample.model.eq(model) & sample.method.eq(method)].sort_values("band")
            ax.plot(s.predicted, s.observed, "-", alpha=.7, color=COLORS[method], linewidth=1.1,
                    label=METHOD_NAMES[method])
            ax.scatter(s.predicted, s.observed, s=14 + 1.2 * np.sqrt(s["count"]),
                       color=COLORS[method], linewidths=0, zorder=2.5)
        ax.set_title(MODEL_NAMES[model])
        ax.set(xlim=(0, ceiling), ylim=(0, ceiling))
        ax.grid(alpha=.16)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for axis in axes[1]:
        axis.set_xlabel("组内平均预测概率")
    for axis in axes[:, 0]:
        axis.set_ylabel("实际出险比例")
    fig.tight_layout(pad=1.2)
    fig.savefig(figures / "reliability_seed41.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    directory = args.input
    metrics, tables, tuning, times, labels = load_verified(directory)
    summary, paired, calibration, high_risk = aggregate(metrics, tables, labels)
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    plot_deltas(paired, figures)
    plot_reliability(calibration, figures)
    for filename, dataset in (
        ("metrics.csv", metrics), ("summary.csv", summary), ("paired.csv", paired),
        ("reliability_bins.csv", calibration), ("high_risk.csv", high_risk),
    ):
        dataset.to_csv(directory / filename, index=False)
    (directory / "run_metadata.json").write_text(
        json.dumps(
            {
                "metrics_rows": len(metrics), "test_policies": labels.size, "test_claims": int(labels.sum()),
                "null_brier": float(np.mean((200 / 3000 - labels) ** 2)),
                "tuning": tuning, "seconds": times,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Verified {len(tables)} sets of predictions and {len(metrics)} paired metric rows.", flush=True)


if __name__ == "__main__":
    main()
