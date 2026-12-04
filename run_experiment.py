"""Run a five-repeat, paired calibration comparison on freMTPL2freq."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from prepare_data import DATA, SEEDS, CALIBRATION, SPLIT_SHA256

ROOT = Path(__file__).resolve().parent
ANNUAL_SHA = "44773ef09a466ed54ce8567c1d4f7ed41ae6385a5834baf777706846d83a236a"
WEIGHT_SHA = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
NUM = ("VehPower", "VehAge", "DrivAge", "BonusMalus", "Density")
CAT = ("Area", "VehBrand", "VehGas", "Region")
FEATURES = (*NUM, *CAT)
EPS = 1e-6


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read_data():
    policies = DATA / "freMTPL2freq_annual.csv"
    manifest = DATA / "split_ids.csv"
    if digest(policies) != ANNUAL_SHA or digest(manifest) != SPLIT_SHA256:
        raise ValueError("The annual data or split manifest differs from the agreed version.")
    data = pd.read_csv(policies, index_col="IDpol")
    split = pd.read_csv(manifest, dtype={"seed": "Int64", "min_calibration_size": "Int64"})
    if not data.index.is_unique or not data.Exposure.eq(1).all():
        raise ValueError("The annual data must contain unique, one-year policies.")
    return data, split


def get_sets(data, split, seed):
    rows = split.loc[split.seed.eq(seed).fillna(False)]
    train = rows.loc[rows.role.eq("train"), "IDpol"].to_numpy()
    calibration = rows.loc[rows.role.eq("calibration")].sort_values(
        ["min_calibration_size", "IDpol"]
    )["IDpol"].to_numpy()
    test = split.loc[split.role.eq("test"), "IDpol"].to_numpy()
    all_ids = np.concatenate((train, calibration, test))
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Overlapping policy IDs in a repeat.")
    y = data.ClaimNb.gt(0).astype("int8")
    if (len(train), len(calibration), len(test), y.loc[train].sum(), y.loc[test].sum()) != (
        3000, 750, 10000, 200, 667
    ):
        raise ValueError("Incorrect sizes or event counts.")
    for size, events in CALIBRATION:
        if y.loc[calibration[:size]].sum() != events:
            raise ValueError(f"Incorrect calibration count at {size}.")
    return train, calibration, test, y


def classical(seed):
    yield (
        "Logistic",
        LogisticRegression(max_iter=2000, random_state=seed),
        {"C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    )
    yield (
        "XGBoost",
        XGBClassifier(
            learning_rate=0.05, tree_method="hist", verbosity=0,
            random_state=seed, n_jobs=1, eval_metric="logloss",
        ),
        {"max_depth": [2, 3, 5], "n_estimators": [100, 250]},
    )
    yield (
        "LightGBM",
        LGBMClassifier(
            learning_rate=0.05, verbosity=-1, random_state=seed, n_jobs=1,
            deterministic=True, force_col_wise=True,
        ),
        {"num_leaves": [7, 15, 31], "n_estimators": [100, 250]},
    )


def fit_classical(name, model, grid, train_x, train_y, seed):
    # Put learned preprocessing inside CV so that it is fit separately in each fold.
    transform = ColumnTransformer(
        [
            ("numeric", StandardScaler() if name == "Logistic" else "passthrough", list(NUM)),
            ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CAT)),
        ]
    ).set_output(transform="pandas")
    pipeline = Pipeline([("features", transform), ("classifier", model)])
    candidates = {f"classifier__{key}": values for key, values in grid.items()}
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = GridSearchCV(
        pipeline, candidates, cv=folds,
        scoring="neg_brier_score", n_jobs=1, error_score="raise",
    ).fit(train_x, train_y)
    trials = [
        {"parameters": {k.removeprefix("classifier__"): v for k, v in params.items()},
         "cv_brier": float(-score)}
        for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])
    ]
    return search, trials


def fit_tabpfn(train_x, train_y, seed, weights):
    import torch
    from tabpfn import TabPFNClassifier

    torch.set_num_threads(4)
    categories = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    categories.fit(train_x.loc[:, list(CAT)])

    def convert(x):
        return np.column_stack(
            (x.loc[:, list(NUM)].to_numpy(), categories.transform(x.loc[:, list(CAT)]))
        ).astype("float32")

    model = TabPFNClassifier(
        model_path=weights, device="cpu", random_state=seed, n_estimators=1,
        categorical_features_indices=list(range(len(NUM), len(FEATURES))),
        fit_mode="fit_with_cache", memory_saving_mode=True, n_jobs=1,
    )
    model.fit(convert(train_x), train_y)
    return model, convert


def validate_probability(values):
    values = np.asarray(values, dtype="float64")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("A model produced an invalid probability.")
    return values


def calibrate(p, y, penalty):
    x = logit(np.clip(p, EPS, 1 - EPS))
    design = np.column_stack((np.ones(x.size), x))
    identity = np.array([0., 1.])

    def objective(params):
        z = design @ params
        diff = params - identity
        loss = np.sum(np.logaddexp(0., z) - y * z) + 0.5 * penalty * (diff @ diff)
        gradient = design.T @ (expit(z) - y) + penalty * diff
        return float(loss), gradient

    result = minimize(objective, identity, jac=True, method="BFGS", options={"gtol": 1e-8})
    gradient = float(np.linalg.norm(result.jac, ord=np.inf))
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun) or gradient > 1e-5:
        raise RuntimeError(f"Calibration failed: {result.message}, gradient={gradient:.3g}")
    a, b = map(float, result.x)
    return a, b, {"intercept": a, "slope": b, "gradient_inf": gradient, "optimizer_success": bool(result.success)}


def scores(y, p):
    clipped = np.clip(p, EPS, 1 - EPS)
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(np.mean(-y * np.log(clipped) - (1 - y) * np.log1p(-clipped))),
        "mean_probability": float(p.mean()),
        "calibration_bias": float(p.mean() - y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
    }


def evaluate(name, seed, probability, y_cal, y_test, predictions, metrics):
    cal, raw_test = probability[:len(y_cal)], probability[len(y_cal):]
    raw_scores = scores(y_test, raw_test)
    predictions[f"{name}_raw"] = raw_test
    test_logit = logit(np.clip(raw_test, EPS, 1 - EPS))
    for size, _ in CALIBRATION:
        metrics.append(dict(seed=seed, model=name, size=size, method="raw", **raw_scores))
        for method, penalty in (("logistic", 0.), ("shrinkage", 1.)):
            a, b, fit = calibrate(cal[:size], y_cal[:size], penalty)
            p = validate_probability(expit(a + b * test_logit))
            predictions[f"{name}_{method}_{size}"] = p
            metrics.append(dict(seed=seed, model=name, size=size, method=method, **scores(y_test, p), **fit))


def run_seed(data, split, seed, weights, directory):
    train, cal, test, y = get_sets(data, split, seed)
    x = data.loc[:, list(FEATURES)]
    train_x, train_y = x.loc[train], y.loc[train].to_numpy()
    query = x.loc[np.concatenate((cal, test))]
    y_cal, y_test = y.loc[cal].to_numpy(), y.loc[test].to_numpy()
    predictions = {"IDpol": test, "is_claim": y_test}
    timings, metrics, parameters = {}, [], {}

    for name, model, grid in classical(seed):
        start = perf_counter()
        search, trials = fit_classical(name, model, grid, train_x, train_y, seed)
        probability = validate_probability(search.predict_proba(query)[:, 1])
        evaluate(name, seed, probability, y_cal, y_test, predictions, metrics)
        parameters[name] = {
            "best": {key.removeprefix("classifier__"): value for key, value in search.best_params_.items()},
            "trials": trials,
        }
        timings[name] = perf_counter() - start
        print(f"Seed {seed} {name} finished in {timings[name]:.1f}s", flush=True)

    name = "TabPFN"
    start = perf_counter()
    model, convert = fit_tabpfn(train_x, train_y, seed, weights)
    batches = []
    for offset in range(0, len(query), 1000):
        batch = convert(query.iloc[offset:offset + 1000])
        batches.append(model.predict_proba(batch)[:, 1])
        print(f"Seed {seed} TabPFN inference {min(offset + 1000, len(query))}/{len(query)}", flush=True)
    evaluate(name, seed, validate_probability(np.concatenate(batches)), y_cal, y_test, predictions, metrics)
    timings[name] = perf_counter() - start
    parameters[name] = {"n_estimators": 1, "fit_mode": "fit_with_cache", "memory_saving_mode": True}
    base = directory / f"seed_{seed}"
    prediction_file = base.with_name(base.name + "_probabilities.csv.gz")
    temporary = prediction_file.with_suffix(".tmp")
    pd.DataFrame(predictions).to_csv(
        temporary, index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.12g"
    )
    temporary.replace(prediction_file)
    record = {
        "seed": seed,
        "code_sha256": digest(Path(__file__)),
        "predictions_sha256": digest(prediction_file),
        "parameters": parameters,
        "seconds": timings,
        "metrics": metrics,
    }
    temporary = base.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(base.with_suffix(".json"))
    print(f"Seed {seed} complete: {len(metrics)} metric rows.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="append", type=int, choices=SEEDS)
    parser.add_argument("--weights", type=Path, default=ROOT / ".venv" / "tabpfn-v2-classifier.ckpt")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    data, split = read_data()
    weights = args.weights.resolve()
    if digest(weights) != WEIGHT_SHA:
        raise ValueError("TabPFN checkpoint hash mismatch.")
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seed or SEEDS:
        record_path = args.output / f"seed_{seed}.json"
        probabilities = args.output / f"seed_{seed}_probabilities.csv.gz"
        if record_path.exists():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record["code_sha256"] != digest(Path(__file__)) or (
                record["predictions_sha256"] != digest(probabilities)
            ):
                raise ValueError(f"Seed {seed} artifacts are inconsistent with the current code or changed.")
            print(f"Seed {seed} already complete and verified.", flush=True)
            continue
        run_seed(data, split, seed, weights, args.output)


if __name__ == "__main__":
    main()
