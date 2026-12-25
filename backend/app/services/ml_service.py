
"""Preprocessing and reproducible tabular ML for stimulation-response targets."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    KFold,
    cross_val_score,
    train_test_split,
)

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)


FEATURES = [
    "wavelength_nm",
    "power_mw",
    "frequency_hz",
    "pulse_width_ms",
    "duration_s",
]


def preprocess_trace(time_s, signal, epochs, config):
    t = np.asarray(time_s, dtype=float)
    y = np.asarray(signal, dtype=float)

    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y) or len(y) < 5:
        raise ValueError(
            "Trace must contain at least five aligned one-dimensional "
            "time and signal samples."
        )

    valid = np.isfinite(t) & np.isfinite(y)
    t, y = t[valid], y[valid]

    if len(t) < 5 or np.any(np.diff(t) <= 0):
        raise ValueError(
            "Trace timestamps must be finite and strictly increasing."
        )

    dt = float(np.median(np.diff(t)))

    method = config.get("baseline_method", "pre_stimulus_mean")

    if method == "percentile":
        baseline = float(
            np.percentile(
                y,
                float(config.get("baseline_percentile", 20))
            )
        )

    elif method == "sliding_window":
        win = max(
            1,
            int(float(config.get("baseline_window_s", 1.0)) / dt)
        )

        if win % 2 == 0:
            win += 1

        baseline = np.array([
            np.median(
                y[
                    max(0, i - win // 2):
                    min(len(y), i + win // 2 + 1)
                ]
            )
            for i in range(len(y))
        ])

    elif method == "pre_stimulus_mean":
        if not epochs:
            raise ValueError(
                "Pre-stimulus baseline requires at least one stimulation epoch."
            )

        first = float(epochs[0]["start_s"])
        pre = float(config.get("pre_stimulus_s", 1.0))

        mask = (t >= first - pre) & (t < first)

        if not np.any(mask):
            raise ValueError(
                "No pre-stimulation samples available for baseline calculation."
            )

        baseline = float(np.mean(y[mask]))

    else:
        raise ValueError(f"Unsupported baseline method: {method}")

    baseline_arr = np.asarray(baseline, dtype=float)

    if np.any(np.abs(baseline_arr) < 1e-12):
        raise ValueError(
            "Baseline is zero or invalid; ΔF/F cannot be computed safely."
        )

    dff = (y - baseline_arr) / baseline_arr

    if config.get("detrend", False):
        from scipy.signal import detrend
        dff = detrend(dff)

    win = int(config.get("smoothing_window_frames", 1))

    if win > 1:
        if win > len(dff):
            raise ValueError(
                "Smoothing window cannot exceed trace length."
            )

        dff = np.convolve(
            dff,
            np.ones(win, dtype=float) / win,
            mode="same"
        )

    norm = config.get("normalization", "none")

    if norm == "zscore":
        sd = float(np.std(dff))

        if sd == 0:
            raise ValueError("Cannot z-score a constant trace.")

        dff = (dff - np.mean(dff)) / sd

    elif norm == "minmax":
        span = float(np.ptp(dff))

        if span == 0:
            raise ValueError("Cannot min-max normalize a constant trace.")

        dff = (dff - np.min(dff)) / span

    elif norm != "none":
        raise ValueError(f"Unsupported normalization: {norm}")

    if not np.all(np.isfinite(dff)):
        raise ValueError(
            "Preprocessing produced non-finite ΔF/F values."
        )

    return dff


def _make_model(algorithm, params, seed):

    if algorithm == "random_forest":

        allowed = {
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "max_features",
        }

        if set(params) - allowed:
            raise ValueError(
                f"Unsupported Random Forest parameters: "
                f"{sorted(set(params) - allowed)}"
            )

        return RandomForestRegressor(
            random_state=seed,
            n_jobs=-1,
            **params
        )

    if algorithm == "gradient_boosting":

        allowed = {
            "n_estimators",
            "learning_rate",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "subsample",
            "loss",
        }

        if set(params) - allowed:
            raise ValueError(
                f"Unsupported Gradient Boosting parameters: "
                f"{sorted(set(params) - allowed)}"
            )

        return GradientBoostingRegressor(
            random_state=seed,
            **params
        )

    if algorithm == "svr":

        allowed = {
            "C",
            "epsilon",
            "kernel",
            "gamma",
            "degree",
        }

        if set(params) - allowed:
            raise ValueError(
                f"Unsupported SVR parameters: "
                f"{sorted(set(params) - allowed)}"
            )

        return Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(**params))
        ])

    raise ValueError(
        "Unsupported algorithm. Choose random_forest, svr, or gradient_boosting."
    )


def train_model(
    rows,
    algorithm,
    params,
    test_size,
    seed,
    cv_folds,
    artifact_path
):

    if len(rows) < 12:
        raise ValueError(
            f"At least 12 usable stimulation-response samples are required; "
            f"found {len(rows)}."
        )

    available = [
        f for f in FEATURES
        if all(r.get(f) is not None for r in rows)
    ]

    if not available:
        raise ValueError(
            "No stimulation feature is consistently available across "
            "the training samples."
        )

    X_all = np.asarray(
        [[float(r[f]) for f in available] for r in rows],
        dtype=float
    )

    y = np.asarray(
        [float(r["target_dff"]) for r in rows],
        dtype=float
    )

    if not np.all(np.isfinite(X_all)) or not np.all(np.isfinite(y)):
        raise ValueError("Training data contains non-finite values.")

    varied_idx = [
        i for i in range(len(available))
        if np.ptp(X_all[:, i]) > 0
    ]

    feature_names = [
        available[i] for i in varied_idx
    ]

    if len(feature_names) < 2:
        raise ValueError(
            "At least two stimulation parameters must vary across trials "
            "to train a meaningful model. Available varying features: "
            + str(feature_names)
        )

    X = X_all[:, varied_idx]

    # Prevent leakage: observations from the same stimulation epoch
    # stay together in either training or testing.
    groups = np.asarray([
        str(r.get("group_id", i))
        for i, r in enumerate(rows)
    ])

    has_group_ids = any(
        "group_id" in r for r in rows
    )

    grouped = has_group_ids

    if grouped:

        n_groups = len(set(groups))

        if n_groups < cv_folds + 2:
            raise ValueError(
                f"Only {n_groups} independent stimulation epochs are "
                f"available; at least {cv_folds + 2} are required for "
                "grouped holdout plus cross-validation."
            )

        n_test_groups = max(
            2,
            int(np.ceil(n_groups * test_size))
        )

        effective_test_size = min(
            0.8,
            n_test_groups / n_groups
        )

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=effective_test_size,
            random_state=seed
        )

        train_idx, test_idx = next(
            splitter.split(X, y, groups)
        )

        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        train_groups = groups[train_idx]

        if len(set(train_groups)) < cv_folds:
            raise ValueError(
                "Not enough independent stimulation epochs in the "
                "training split for the requested CV folds."
            )

        cv = GroupKFold(n_splits=cv_folds)

        cv_scores = cross_val_score(
            _make_model(algorithm, params, seed),
            X_train,
            y_train,
            cv=cv.split(X_train, y_train, train_groups),
            scoring="r2",
            error_score="raise"
        )

    else:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=seed
        )

        if len(y_train) < cv_folds or len(y_test) < 2:
            raise ValueError(
                "Training/test split is too small for the requested "
                "cross-validation folds."
            )

        cv = KFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=seed
        )

        cv_scores = cross_val_score(
            _make_model(algorithm, params, seed),
            X_train,
            y_train,
            cv=cv,
            scoring="r2",
            error_score="raise"
        )

    model = _make_model(
        algorithm,
        params,
        seed
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae": float(mean_absolute_error(y_test, pred)),
        "cv_r2_mean": float(np.mean(cv_scores)),
        "cv_r2_std": float(np.std(cv_scores)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_samples": int(len(y)),
        "n_features": int(len(feature_names)),
        "features_used": feature_names,
        "grouped_split": bool(grouped),
    }

    Path(artifact_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "features": feature_names,
            "algorithm": algorithm
        },
        artifact_path
    )

    fitted = (
        model.named_steps.get("svr")
        if isinstance(model, Pipeline)
        else model
    )

    importances = None

    if hasattr(fitted, "feature_importances_"):
        importances = [
            {
                "feature": f,
                "importance": float(v)
            }
            for f, v in zip(
                feature_names,
                fitted.feature_importances_
            )
        ]

    return (
        metrics,
        y_test.tolist(),
        pred.tolist(),
        importances
    )


def load_model(artifact_path):

    payload = joblib.load(artifact_path)

    # Backward compatibility with older model artifacts.
    if isinstance(payload, dict) and "model" in payload:
        return (
            payload["model"],
            payload.get("features", FEATURES)
        )

    return payload, FEATURES
