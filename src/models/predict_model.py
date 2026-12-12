import json
import logging
import pathlib
import sys
import joblib
import mlflow
import mlflow.data
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
logger = logging.getLogger(__name__)
ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PARAMS_PATH = ROOT / "params.yaml"
def resolve_path(p, root=ROOT):
    if isinstance(p, (list, tuple)):
        return root.joinpath(*p)
    return root / p
def setup_logging(log_path=None):
    handlers = [logging.StreamHandler()]
    if log_path:
        log_path = pathlib.Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", handlers=handlers, force=True)
def load_params(path=PARAMS_PATH):
    with open(path, "r") as f:
        params = yaml.safe_load(f)
    logger.info("Parameters loaded from %s", path)
    return params
def load_model(path):
    model = joblib.load(path)
    logger.info("Model loaded from %s", path)
    return model
def load_data(path, drop_columns=()):
    data = pd.read_csv(path)
    if data.empty:
        raise ValueError("Test data is empty")
    missing = [c for c in drop_columns if c not in data.columns]
    if missing:
        logger.warning("drop_columns not present in test data: %s", missing)
    data = data.drop(columns=[c for c in drop_columns if c in data.columns])
    logger.info("Test data loaded from %s: %s", path, data.shape)
    return data
def validate_data(data, target):
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' not found")
    if data[target].isnull().any():
        raise ValueError("Target column contains missing values")
    if not pd.api.types.is_numeric_dtype(data[target]):
        raise ValueError("Target column must be numeric for regression metrics")
    return data
def evaluate_model(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    if (y_true == 0).any():
        logger.warning("Target contains zeros; MAPE is unreliable")
    metrics = {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(mse ** 0.5),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
    }
    logger.info("Evaluation metrics: %s", metrics)
    return metrics
def save_predictions(y_true, y_pred, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"actual": y_true.to_numpy(), "prediction": y_pred})
    out["residual"] = out["actual"] - out["prediction"]
    out.to_csv(path, index=False)
    logger.info("Predictions saved to %s", path)
def save_metrics(metrics, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))
    logger.info("Metrics saved to %s", path)
def final_estimator_name(model):
    steps = getattr(model, "steps", None)
    return type(steps[-1][1]).__name__ if steps else type(model).__name__
def setup_mlflow(params):
    cfg = params.get("mlflow", {})
    uri = cfg.get("tracking_uri") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.get("experiment_name", "default"))
    return cfg
def log_dataset(df, csv_path, name, context, target=None):
    """Register a dataset on the active run and upload the source CSV."""
    dataset = mlflow.data.from_pandas(df, source=str(csv_path), name=name, targets=target)
    mlflow.log_input(dataset, context=context)
    mlflow.log_artifact(str(csv_path), artifact_path="data")
    logger.info("Logged %s dataset (%d rows) from %s", name, len(df), csv_path)
def start_eval_run(cfg):
    run_id_path = resolve_path(cfg.get("run_id_path", "reports/mlflow_run_id.txt"))
    if run_id_path.exists():
        run_id = run_id_path.read_text().strip()
        try:
            mlflow.get_run(run_id)
        except Exception:
            logger.warning("Run %s not found in tracking backend; starting a new run", run_id)
        else:
            logger.info("Resuming MLflow run %s", run_id)
            return mlflow.start_run(run_id=run_id)
    else:
        logger.warning("No run id file found; starting a new MLflow run")
    return mlflow.start_run(run_name="evaluate")
def evaluate_all_models(index_path, X_test, y_test, out_dir):
    """Evaluate every model family listed in the train index and log its test
    metrics and predictions to that model's nested MLflow run."""
    index_path = pathlib.Path(index_path)
    if not index_path.exists():
        logger.warning("No all-models index at %s; skipping per-model evaluation", index_path)
        return {}
    index = json.loads(index_path.read_text())
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = MlflowClient()
    results = {}
    for name, info in index.items():
        try:
            model = load_model(info["model_path"])
            preds = model.predict(X_test)
            metrics = evaluate_model(y_test, preds)
        except Exception:
            logger.exception("Evaluation failed for model '%s'; skipping", name)
            continue
        pred_file = out_dir / f"{name}_predictions.csv"
        save_predictions(y_test, preds, pred_file)
        for key, value in metrics.items():
            client.log_metric(info["run_id"], f"test_{key}", value)
        client.log_artifact(info["run_id"], str(pred_file))
        results[name] = metrics
        logger.info("Logged test metrics to nested run of '%s'", name)
    return results
def main():
    setup_logging()
    params = load_params()
    pred_cfg = params["predict"]
    setup_logging(resolve_path(pred_cfg["log_path"]))
    target = params["regression"]["target"]
    mlflow_cfg = setup_mlflow(params)
    model = load_model(resolve_path(params["regression"]["model_path"]))
    test_csv = resolve_path(params["data"]["test_path"])
    data = load_data(test_csv, params["data"].get("drop_columns", []))
    data = validate_data(data, target)
    X_test = data.drop(columns=[target])
    y_test = data[target]
    predictions = model.predict(X_test)
    metrics = evaluate_model(y_test, predictions)
    pred_path = resolve_path(pred_cfg["output_path"])
    metrics_path = resolve_path(pred_cfg["metrics_path"])
    save_predictions(y_test, predictions, pred_path)
    save_metrics(metrics, metrics_path)
    index_path = resolve_path(mlflow_cfg.get("models_index_path", "reports/all_models.json"))
    all_dir = resolve_path(pred_cfg.get("all_models_dir", pathlib.Path(pred_path).parent / "all_models"))
    all_results = evaluate_all_models(index_path, X_test, y_test, all_dir)
    all_metrics_path = pathlib.Path(metrics_path).parent / "all_models_metrics.json"
    if all_results:
        save_metrics(all_results, all_metrics_path)
    with start_eval_run(mlflow_cfg):
        log_dataset(data, test_csv, name="test", context="testing", target=target)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_param("final_estimator", final_estimator_name(model))
        mlflow.log_param("n_test_rows", len(data))
        mlflow.log_artifact(str(pred_path))
        mlflow.log_artifact(str(metrics_path))
        if all_results:
            mlflow.log_artifact(str(all_metrics_path))
    print("Model:", final_estimator_name(model))
    print("\nEvaluation Metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    if all_results:
        print("\nAll models (test):")
        for model_name, m in sorted(all_results.items(), key=lambda kv: kv[1]["R2"], reverse=True):
            print(f"{model_name}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items()))
if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Program execution failed")
        sys.exit(1)