"""Prepare, run and verify the supplementary 5 x 5 stratified evaluation."""

import argparse
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import run_experiment as original
from prepare_data import CALIBRATION, SPLIT_SHA256, choose, sorted_groups


OUTPUT = original.ROOT / "results_repeated_cv"
REPEATS = range(101, 106)
MODELS = ("Logistic", "XGBoost", "LightGBM", "TabPFN")
METHODS = ("raw", "logistic", "shrinkage")


def write_bytes(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def freeze(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Saved input differs from the regenerated design: {path}")
    else:
        write_bytes(path, content)


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def strata(events):
    return [events.index[~events].tolist(), events.index[events].tolist()]


def make_fold(events, train_pool, test, seed):
    groups = sorted_groups(strata(events.iloc[train_pool]), f"repeated-cv-train-{seed}")
    rows = [(seed, "test", 0, i) for i in events.index[test]]
    rows.extend((seed, "train", 0, i) for i in choose(groups, 0, 3000, 0, 200))
    start, positives = 3000, 200
    for size, count in CALIBRATION:
        stop, end_positives = 3000 + size, 200 + count
        block = choose(groups, start, stop, positives, end_positives)
        rows.extend((seed, "calibration", size, i) for i in block)
        start, positives = stop, end_positives
    return pd.DataFrame(rows, columns=["seed", "role", "min_calibration_size", "IDpol"])


def prepare(data, old_split, output):
    events = data.loc[~data.index.isin(old_split.IDpol), "ClaimNb"].gt(0)
    groups = sorted_groups(strata(events), "repeated-cv-pool-v1")
    ids = choose(groups, 0, 50000, 0, 3335)
    events = events.loc[ids]
    if len(events) != 50000 or events.sum() != 3335:
        raise ValueError("Incorrect pool size or event count")
    pool_path = output / "pool.csv"
    freeze(pool_path, csv_bytes(events.astype(int).rename("is_claim").reset_index()))
    manifest = {"annual_sha256": original.ANNUAL_SHA, "original_split_sha256": SPLIT_SHA256,
                "pool_sha256": original.digest(pool_path), "folds": []}
    folds = []
    for repeat in REPEATS:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat)
        held_out = []
        for fold, (train_pool, test) in enumerate(splitter.split(ids, events), 1):
            seed = repeat * 10 + fold
            rel = Path(f"repeat_{repeat}") / f"fold_{fold}"
            directory = output / rel
            directory.mkdir(parents=True, exist_ok=True)
            split = make_fold(events, train_pool, test, seed)
            _, _, test_ids, _ = original.get_sets(data, split, seed)
            held_out.extend(test_ids)
            split_path = directory / "split.csv"
            freeze(split_path, csv_bytes(split))
            manifest["folds"].append({"repeat": repeat, "fold": fold, "seed": seed,
                                      "path": (rel / "split.csv").as_posix(),
                                      "sha256": original.digest(split_path)})
            folds.append((repeat, fold, seed, directory))
        if sorted(held_out) != ids:
            raise ValueError(f"Test folds do not partition the pool in repeat {repeat}")
    freeze(output / "manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
    return folds


def verified_metrics(data, split, seed, directory):
    record = json.loads((directory / f"seed_{seed}.json").read_text(encoding="utf-8"))
    predictions = directory / f"seed_{seed}_probabilities.csv.gz"
    expected_inputs = {"split_sha256": original.digest(directory / "split.csv"),
                       "weights_sha256": original.WEIGHT_SHA}
    saved_inputs = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    if (saved_inputs != expected_inputs or record["seed"] != seed
            or record["code_sha256"] != original.digest(Path(original.__file__))
            or record["predictions_sha256"] != original.digest(predictions)):
        raise ValueError(f"Input or result checksum mismatch: {directory}")
    table = pd.read_csv(predictions)
    ids = split.loc[split.role.eq("test"), "IDpol"].to_numpy()
    labels = data.loc[ids, "ClaimNb"].gt(0).astype(int).to_numpy()
    if not np.array_equal(ids, table.IDpol) or not np.array_equal(labels, table.is_claim):
        raise ValueError(f"Test policies or labels differ: {directory}")
    metrics = pd.DataFrame(record["metrics"])
    expected = pd.MultiIndex.from_product([MODELS, [n for n, _ in CALIBRATION], METHODS])
    keys = pd.MultiIndex.from_frame(metrics[["model", "size", "method"]])
    if len(keys) != len(expected) or not expected.difference(keys).empty or not metrics.seed.eq(seed).all():
        raise ValueError(f"Missing, unexpected or duplicated metric rows: {directory}")
    for row in metrics.itertuples():
        suffix = "raw" if row.method == "raw" else f"{row.method}_{row.size}"
        p = original.validate_probability(table[f"{row.model}_{suffix}"].to_numpy())
        reconstructed = np.mean((labels - p) ** 2)
        if not np.isclose(reconstructed, row.brier, rtol=0, atol=1e-10):
            raise ValueError(f"Brier mismatch: {directory}, {row.model}, {suffix}")
    return metrics


def run_fold(data, seed, directory, weights):
    split = pd.read_csv(directory / "split.csv")
    record_path = directory / f"seed_{seed}.json"
    if not record_path.exists():
        inputs = {"split_sha256": original.digest(directory / "split.csv"),
                  "weights_sha256": original.WEIGHT_SHA}
        freeze(directory / "inputs.json", json.dumps(inputs, indent=2).encode("utf-8"))
        original.run_seed(data, split, seed, weights, directory)
    verified_metrics(data, split, seed, directory)
    print(f"Verified {directory.parent.name}/{directory.name}", flush=True)


def summarize(data, folds, output):
    frames = []
    for repeat, fold, seed, directory in folds:
        if not (directory / f"seed_{seed}.json").is_file():
            raise ValueError(f"Fold not complete: {directory}")
        metrics = verified_metrics(data, pd.read_csv(directory / "split.csv"), seed, directory)
        frames.append(metrics.assign(repeat=repeat, fold=fold))
    metrics = pd.concat(frames, ignore_index=True)
    wide = metrics.pivot(index=["repeat", "fold", "model", "size"], columns="method", values="brier")
    paired = pd.DataFrame({f"shrink_minus_{m}": wide.shrinkage - wide[m] for m in ("logistic", "raw")})
    def wins(differences):
        return int((differences < 0).sum())

    summary = paired.groupby(["model", "size"]).agg(["mean", "std", wins])
    summary.columns = [f"{key}_{stat}" for key, stat in summary.columns]
    large = wide.xs(750, level="size")
    rank = pd.DataFrame({"tabpfn_shrink": large.xs("TabPFN", level="model").shrinkage,
                         "xgboost_raw": large.xs("XGBoost", level="model").raw})
    diff = rank["tabpfn_shrink"] - rank["xgboost_raw"]
    rank["difference"] = diff
    ranking = pd.DataFrame([{"mean_difference": diff.mean(), "tabpfn_wins": int((diff < 0).sum()),
                             "xgboost_wins": int((diff > 0).sum()), "ties": int((diff == 0).sum())}])
    for name, frame in (("metrics", metrics), ("paired", paired.reset_index()),
                        ("summary", summary.reset_index()), ("ranking_by_fold", rank.reset_index()),
                        ("ranking_summary", ranking)):
        write_bytes(output / f"{name}.csv", csv_bytes(frame))
    print(f"Verified and summarized {len(metrics)} metric rows from {len(folds)} folds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summarize"))
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="Directory for fold inputs, predictions and summaries (default: results_repeated_cv).")
    parser.add_argument("--first-fold", action="store_true", help="Run only repeat 101, fold 1.")
    parser.add_argument("--weights", type=Path, default=original.ROOT / ".venv" / "tabpfn-v2-classifier.ckpt")
    args = parser.parse_args()
    if args.first_fold and args.action != "run":
        parser.error("--first-fold is only valid with run")
    data, old = original.read_data()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".run.lock"), timeout=0):
        folds = prepare(data, old, output)
        print("Verified pool of 50,000 policies and all 25 fold manifests.", flush=True)
        if args.action == "prepare":
            return
        if args.action == "run":
            if original.digest(args.weights) != original.WEIGHT_SHA:
                raise ValueError("TabPFN checkpoint hash mismatch")
            for _, _, seed, directory in (folds[:1] if args.first_fold else folds):
                run_fold(data, seed, directory, args.weights)
            if args.first_fold:
                return
        summarize(data, folds, output)


if __name__ == "__main__":
    main()
