import tempfile
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .metrics import holdout_metrics
from .task import infer_task_type


@dataclass
class TrainResult:
    task_type: str
    target: str
    experiment_name: str
    best_name: str
    setup_summary: pd.DataFrame
    leaderboard: pd.DataFrame
    model: Any
    holdout_metrics: dict
    model_bytes: bytes


@dataclass
class MultiTrainResult:
    task_type: str
    target: str
    experiments: List[TrainResult]

    @property
    def best_experiment(self) -> TrainResult:
        if not self.experiments:
            raise ValueError("No experiments were run.")

        def key_fn(r: TrainResult) -> float:
            m = r.holdout_metrics or {}
            if r.task_type == "regression":
                return float(m.get("r2", float("-inf")))
            return float(m.get("accuracy", float("-inf")))

        return sorted(self.experiments, key=key_fn, reverse=True)[0]


def _safe_setup(setup_func, *, required: Dict[str, Any], optional: Dict[str, Any]) -> None:
    sig = inspect.signature(setup_func)
    allowed = set(sig.parameters.keys())
    kwargs = {**required, **{k: v for k, v in optional.items() if k in allowed}}
    setup_func(**kwargs)


def _arrow_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(lambda x: "" if x is None else str(x))
    return out


def _pull_or_empty(pull_func) -> pd.DataFrame:
    try:
        out = pull_func()
        df = out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)
        return _arrow_safe_df(df)
    except Exception:
        return pd.DataFrame()


def _safe_compare_models(compare_models_func, *, include: Optional[List[str]] = None) -> Any:
    sig = inspect.signature(compare_models_func)
    allowed = set(sig.parameters.keys())
    kwargs: Dict[str, Any] = {}
    if include and "include" in allowed:
        kwargs["include"] = include
    return compare_models_func(**kwargs)


def _available_model_ids(models_func) -> Optional[List[str]]:
    """
    Return available model IDs from PyCaret `models()` if present.
    This reflects optional dependencies installed in the environment.
    """
    try:
        df = models_func()
        if isinstance(df, pd.DataFrame):
            if "ID" in df.columns:
                return [str(x) for x in df["ID"].tolist()]
            return [str(x) for x in df.index.tolist()]
    except Exception:
        return None
    return None


def _filter_include_by_available(include: Optional[List[str]], available: Optional[List[str]]) -> Optional[List[str]]:
    if not include:
        return None
    if not available:
        return include
    allowed = set(str(x) for x in available)
    kept = [m for m in include if str(m) in allowed]
    return kept or None


def model_family_ids(task_type: str) -> Dict[str, List[str]]:
    if task_type == "regression":
        return {
            "tree": ["rf", "et", "dt", "gbr", "xgboost", "lightgbm", "catboost", "ada"],
            "linear": ["lr", "ridge", "lasso", "en", "lar", "br", "huber", "omp", "par"],
            "distance": ["knn"],
            "svm": ["svm"],
        }

    return {
        "tree": ["rf", "et", "dt", "gbc", "xgboost", "lightgbm", "catboost", "ada"],
        "linear": ["lr", "ridge", "lda", "qda"],
        "distance": ["knn"],
        "svm": ["svm"],
        "bayes": ["nb"],
    }


def train_pycaret_automl(
    df: pd.DataFrame,
    *,
    target: str,
    test_size: float,
    cv_folds: int,
    random_state: int,
    setup_options: Dict[str, Any] | None = None,
    include_models: Optional[List[str]] = None,
    experiment_name: str = "Experiment",
) -> TrainResult:
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found in dataframe.")

    work = df.copy()
    y = work[target].dropna()
    work = work.loc[y.index]
    task_type = infer_task_type(y)

    if not (0.1 <= float(test_size) <= 0.9):
        raise ValueError("Invalid test size.")

    if task_type == "classification":
        from pycaret.classification import compare_models, finalize_model, models, predict_model, pull, save_model, setup

        train_df, holdout_df = train_test_split(
            work,
            test_size=float(test_size),
            random_state=int(random_state),
            stratify=work[target],
        )

        required = {
            "data": train_df,
            "target": target,
            "test_data": holdout_df,
        }
        optional = {
            "fold": int(cv_folds),
            "session_id": int(random_state),
            "html": False,
            "verbose": False,
            **(setup_options or {}),
        }
        _safe_setup(setup, required=required, optional=optional)
        setup_summary = _pull_or_empty(pull)

        available = _available_model_ids(models)
        include_filtered = _filter_include_by_available(include_models, available)
        best = _safe_compare_models(compare_models, include=include_filtered)
        leaderboard = _pull_or_empty(pull)
        final = finalize_model(best)

        preds = predict_model(final, data=holdout_df)
        y_true = holdout_df[target].to_numpy()
        if "prediction_label" in preds.columns:
            y_pred = preds["prediction_label"].to_numpy()
        elif "Label" in preds.columns:
            y_pred = preds["Label"].to_numpy()
        else:
            y_pred = y_true

        metrics = holdout_metrics("classification", y_true=np.asarray(y_true), y_pred=np.asarray(y_pred))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pycaret_model"
            save_model(final, str(p))
            model_bytes = Path(f"{p}.pkl").read_bytes()

        return TrainResult(
            task_type="classification",
            target=target,
            experiment_name=experiment_name,
            best_name=type(best).__name__,
            setup_summary=setup_summary,
            leaderboard=leaderboard if isinstance(leaderboard, pd.DataFrame) else pd.DataFrame(leaderboard),
            model=final,
            holdout_metrics=metrics,
            model_bytes=model_bytes,
        )

    from pycaret.regression import compare_models, finalize_model, models, predict_model, pull, save_model, setup

    train_df, holdout_df = train_test_split(
        work,
        test_size=float(test_size),
        random_state=int(random_state),
    )

    required = {
        "data": train_df,
        "target": target,
        "test_data": holdout_df,
    }
    optional = {
        "fold": int(cv_folds),
        "session_id": int(random_state),
        "html": False,
        "verbose": False,
        **(setup_options or {}),
    }
    _safe_setup(setup, required=required, optional=optional)
    setup_summary = _pull_or_empty(pull)

    available = _available_model_ids(models)
    include_filtered = _filter_include_by_available(include_models, available)
    best = _safe_compare_models(compare_models, include=include_filtered)
    leaderboard = _pull_or_empty(pull)
    final = finalize_model(best)

    preds = predict_model(final, data=holdout_df)
    y_true = holdout_df[target].to_numpy()
    if "prediction_label" in preds.columns:
        y_pred = preds["prediction_label"].to_numpy()
    elif "Label" in preds.columns:
        y_pred = preds["Label"].to_numpy()
    else:
        y_pred = y_true

    metrics = holdout_metrics("regression", y_true=np.asarray(y_true), y_pred=np.asarray(y_pred))

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pycaret_model"
        save_model(final, str(p))
        model_bytes = Path(f"{p}.pkl").read_bytes()

    return TrainResult(
        task_type="regression",
        target=target,
        experiment_name=experiment_name,
        best_name=type(best).__name__,
        setup_summary=setup_summary,
        leaderboard=leaderboard if isinstance(leaderboard, pd.DataFrame) else pd.DataFrame(leaderboard),
        model=final,
        holdout_metrics=metrics,
        model_bytes=model_bytes,
    )


def run_multi_experiments(
    df: pd.DataFrame,
    *,
    target: str,
    test_size: float,
    cv_folds: int,
    random_state: int,
    experiments: List[Dict[str, Any]],
) -> MultiTrainResult:
    # Infer task_type once (for UI + family mapping)
    y = df[target].dropna() if target in df.columns else pd.Series([], dtype="float")
    task_type = infer_task_type(y) if len(y) else "classification"

    results: List[TrainResult] = []
    for exp in experiments:
        name = str(exp.get("name", "Experiment"))
        setup_opts = dict(exp.get("setup_options", {}) or {})
        include = exp.get("include_models")
        results.append(
            train_pycaret_automl(
                df,
                target=target,
                test_size=test_size,
                cv_folds=cv_folds,
                random_state=random_state,
                setup_options=setup_opts,
                include_models=include,
                experiment_name=name,
            )
        )

    return MultiTrainResult(task_type=task_type, target=target, experiments=results)

