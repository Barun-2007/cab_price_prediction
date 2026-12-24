import json
import logging
import os
import pathlib
import mlflow
import mlflow.data
import mlflow.sklearn
import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier, LGBMRegressor
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from optuna.trial import FixedTrial
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, SGDClassifier, SGDRegressor
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor
logger = logging.getLogger(__name__)
ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PARAMS_PATH = ROOT / "params.yaml"
def load_params(path=PARAMS_PATH):
    with open(path, "r") as f:
        return yaml.safe_load(f)
def resolve_path(p, root=ROOT):
    if isinstance(p, (list, tuple)):
        return root.joinpath(*p)
    return root / p
PARAMS = load_params()
GENERAL = PARAMS["general"]
SEED = GENERAL["seed"]
def setup_logging(log_path=None):
    handlers = [logging.StreamHandler()]
    if log_path:
        log_path = pathlib.Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    logging.basicConfig(level=getattr(logging, GENERAL.get("log_level", "INFO")), format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", handlers=handlers, force=True)
def setup_mlflow():
    cfg = PARAMS.get("mlflow", {})
    uri = os.environ.get("MLFLOW_TRACKING_URI") or cfg.get("tracking_uri") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.get("experiment_name", "default"))
    logger.info("MLflow tracking uri: %s", uri)
    return cfg
def log_dataset(df, csv_path, name, context, target=None):
    dataset = mlflow.data.from_pandas(df, source=str(csv_path), name=name, targets=target)
    mlflow.log_input(dataset, context=context)
    mlflow.log_artifact(str(csv_path), artifact_path="data")
    logger.info("Logged %s dataset (%d rows) from %s", name, len(df), csv_path)
def log_project_files():
    for p in sorted((ROOT / "src").rglob("*.py")):
        mlflow.log_artifact(str(p), "code/" + p.parent.relative_to(ROOT).as_posix())
    for n in ["params.yaml", "dvc.yaml", "dvc.lock"]:
        p = ROOT / n
        if p.exists():
            mlflow.log_artifact(str(p), "config")
    bf_log = resolve_path(PARAMS["build_features"].get("log_file", "logs/build_features.log"))
    if bf_log.exists():
        mlflow.log_artifact(str(bf_log), "logs")
def split_feature_types(X):
    numeric = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    datetime_cols = X.select_dtypes(include=["datetime", "datetimetz", "timedelta"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric and c not in datetime_cols]
    if datetime_cols:
        logger.warning("Datetime columns are ignored: %s", datetime_cols)
    logger.info("Found %d numeric and %d categorical features", len(numeric), len(categorical))
    return numeric, categorical
def build_preprocessor(X):
    numeric, categorical = split_feature_types(X)
    num = SkPipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = SkPipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])
build_classification_preprocessor = build_preprocessor
build_regression_preprocessor = build_preprocessor
def suggest_one(trial, key, spec, high=None):
    kind = spec["type"]
    if kind == "int":
        return trial.suggest_int(key, spec["low"], spec["high"] if high is None else high)
    if kind == "float":
        return trial.suggest_float(key, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "categorical":
        return trial.suggest_categorical(key, spec["choices"])
    raise ValueError(f"Unknown param type '{kind}' for '{key}'")
def suggest_kwargs(trial, prefix, specs):
    kwargs = {}
    for name, spec in specs.items():
        high = None
        if spec.get("max_by_depth"):
            depth = kwargs.get("max_depth")
            if depth is None:
                raise ValueError(f"'{name}' needs 'max_depth' defined before it in params.yaml")
            if depth > 0:
                high = max(spec["low"], min(spec["high"], 2 ** depth - 1))
        kwargs[name] = suggest_one(trial, f"{prefix}_{name}", spec, high)
    return kwargs
def make_suggester(model_cls, prefix, cfg):
    fixed = cfg.get("fixed", {})
    def suggest(trial):
        kwargs = suggest_kwargs(trial, prefix, cfg["params"])
        return model_cls(**{**kwargs, **fixed, "random_state": SEED})
    return suggest
SOLVERS_BY_PENALTY = {"l2": {"lbfgs", "liblinear", "saga", "newton-cg", "sag"}, "l1": {"liblinear", "saga"}, "elasticnet": {"saga"}}
def make_logreg_suggester(prefix, cfg):
    specs = cfg["params"]
    def suggest(trial):
        penalty = suggest_one(trial, f"{prefix}_penalty", specs["penalty"])
        C = suggest_one(trial, f"{prefix}_C", specs["C"])
        max_iter = suggest_one(trial, f"{prefix}_max_iter", specs["max_iter"])
        allowed = [s for s in specs["solver"]["choices"] if s in SOLVERS_BY_PENALTY[penalty]]
        if not allowed:
            raise optuna.TrialPruned()
        solver = trial.suggest_categorical(f"{prefix}_solver_{penalty}", allowed)
        kwargs = dict(penalty=penalty, solver=solver, C=C, max_iter=max_iter, random_state=SEED)
        class_weight = suggest_one(trial, f"{prefix}_class_weight", specs["class_weight"])
        if class_weight is not None:
            kwargs["class_weight"] = class_weight
        if penalty == "elasticnet":
            kwargs["l1_ratio"] = suggest_one(trial, f"{prefix}_l1_ratio", specs["l1_ratio"])
        return LogisticRegression(**kwargs)
    return suggest
CLASSIFIER_CLASSES = {"xgb": XGBClassifier, "lgbm": LGBMClassifier, "rf": RandomForestClassifier, "sgd": SGDClassifier, "dt": DecisionTreeClassifier}
REGRESSOR_CLASSES = {"xgb": XGBRegressor, "lgbm": LGBMRegressor, "rf": RandomForestRegressor, "sgd": SGDRegressor, "elasticnet": ElasticNet, "dt": DecisionTreeRegressor}
def build_space(classes, models_cfg, custom=None):
    custom = custom or {}
    space = {}
    for name, cfg in models_cfg.items():
        if name in custom:
            space[name] = custom[name](name, cfg)
        elif name in classes:
            space[name] = make_suggester(classes[name], name, cfg)
        else:
            raise KeyError(f"Model '{name}' in params.yaml is not supported")
    logger.info("Built search space with models: %s", list(space))
    return space
CLASSIFIER_SPACE = build_space(CLASSIFIER_CLASSES, PARAMS["classification"]["models"], custom={"logreg": make_logreg_suggester})
REGRESSOR_SPACE = build_space(REGRESSOR_CLASSES, PARAMS["regression"]["models"])
def make_adasyn():
    return ADASYN(random_state=SEED, n_neighbors=GENERAL["adasyn_neighbors"])
def build_pipeline(preprocessor, model, resampler=None):
    steps = [("preprocessor", preprocessor)]
    if resampler is not None:
        steps.append(("adasyn", resampler))
    steps.append(("model", model))
    return Pipeline(steps)
def cv_score(pipe, X, y, cv, scoring):
    try:
        return cross_val_score(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise").mean()
    except Exception as e:
        logger.warning("Trial pruned: %s", e)
        raise optuna.TrialPruned()
def make_objective(X, y, preprocessor, space, cv, scoring, resampler_factory=None):
    def objective(trial):
        model_name = trial.suggest_categorical("model", list(space))
        model = space[model_name](trial)
        resampler = resampler_factory() if resampler_factory else None
        pipe = build_pipeline(preprocessor, model, resampler)
        return cv_score(pipe, X, y, cv, scoring)
    return objective
def run_study(objective, n_trials, metric_name):
    logger.info("Starting study with %d trials (metric: %s)", n_trials, metric_name)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("All trials failed or were pruned; check params.yaml and the logs")
    logger.info("best_%s: %s", metric_name, study.best_value)
    logger.info("best_params: %s", study.best_params)
    return study
def best_trial_per_model(study):
    best, counts = {}, {}
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        name = t.params.get("model")
        if name is None:
            continue
        counts[name] = counts.get(name, 0) + 1
        if name not in best or t.value > best[name].value:
            best[name] = t
    return best, counts
def rebuild_pipeline(params, preprocessor, space, resampler_factory=None):
    trial = FixedTrial(params)
    model_name = trial.suggest_categorical("model", list(space))
    logger.info("Rebuilding pipeline with model: %s", model_name)
    model = space[model_name](trial)
    resampler = resampler_factory() if resampler_factory else None
    return build_pipeline(preprocessor, model, resampler)
def rebuild_best_pipeline(study, preprocessor, space, resampler_factory=None):
    return rebuild_pipeline(study.best_params, preprocessor, space, resampler_factory)
def log_all_models(study, train_data, target, metric_name, models_dir):
    X = train_data.drop(columns=[target])
    y = train_data[target]
    best, counts = best_trial_per_model(study)
    overall_best = study.best_trial.number
    models_dir = pathlib.Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, t in sorted(best.items(), key=lambda kv: kv[1].value, reverse=True):
        params = {(k[len(name) + 1:] if k.startswith(f"{name}_") else k): v for k, v in t.params.items() if k != "model"}
        try:
            pipe = rebuild_pipeline(t.params, build_preprocessor(X), REGRESSOR_SPACE)
            pipe.fit(X, y)
        except Exception as e:
            logger.warning("Skipping %s: refit with best params failed (%s)", name, e)
            continue
        model_path = models_dir / f"{name}.joblib"
        joblib.dump(pipe, model_path)
        with mlflow.start_run(run_name=name, nested=True) as child:
            mlflow.set_tags({"model": name, "is_overall_best": str(t.number == overall_best)})
            mlflow.log_params(params)
            mlflow.log_param("best_trial_number", t.number)
            mlflow.log_param("n_completed_trials", counts[name])
            mlflow.log_metric(f"best_cv_{metric_name}", t.value)
            sample = X.head(100)
            signature = infer_signature(sample, pipe.predict(sample))
            try:
                mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle", signature=signature, input_example=X.head(5))
            except Exception as e:
                logger.warning("log_model failed for %s (%s); logging joblib file instead", name, e)
                mlflow.log_artifact(str(model_path), artifact_path="model_joblib")
            index[name] = {"run_id": child.info.run_id, "model_path": str(model_path), f"best_cv_{metric_name}": t.value, "best_trial_number": t.number, "is_overall_best": t.number == overall_best, "params": params}
        logger.info("Logged nested run for %s (cv %s=%.4f)", name, metric_name, t.value)
    return index
def prepare_classification_data(train_data, test_data, target=None):
    target = target or PARAMS["classification"]["target"]
    X_train = train_data.drop(target, axis=1)
    X_test = test_data.drop(target, axis=1)
    le = LabelEncoder()
    y_train = le.fit_transform(train_data[target])
    y_test = le.transform(test_data[target])
    logger.info("Prepared classification data: train=%s test=%s", X_train.shape, X_test.shape)
    return X_train, X_test, y_train, y_test, le
def tune_classifier(X_train, y_train, n_trials=None):
    cfg = PARAMS["classification"]
    preprocessor = build_preprocessor(X_train)
    cv = StratifiedKFold(n_splits=cfg["cv_splits"], shuffle=True, random_state=SEED)
    objective = make_objective(X_train, y_train, preprocessor, CLASSIFIER_SPACE, cv, scoring=cfg["scoring"], resampler_factory=make_adasyn)
    return run_study(objective, n_trials or cfg["n_trials"], cfg["scoring"])
def evaluate_classifier(study, X_train, y_train, X_test, y_test, le=None):
    pipe = rebuild_best_pipeline(study, build_preprocessor(X_train), CLASSIFIER_SPACE, make_adasyn)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    logger.info("test f1_macro: %.4f", f1_score(y_test, pred, average="macro"))
    logger.info("classification report:\n%s", classification_report(y_test, pred, target_names=None if le is None else le.classes_))
    return pipe
def regression_tuning(train_data, target=None, n_trials=None):
    cfg = PARAMS["regression"]
    target = target or cfg["target"]
    X = train_data.drop(columns=[target])
    y = train_data[target]
    cv = KFold(n_splits=cfg["cv_splits"], shuffle=True, random_state=SEED)
    objective = make_objective(X, y, build_preprocessor(X), REGRESSOR_SPACE, cv, scoring=cfg["scoring"])
    return run_study(objective, n_trials or cfg["n_trials"], cfg["scoring"])
def fit_best_regressor(study, train_data, target=None):
    target = target or PARAMS["regression"]["target"]
    X = train_data.drop(columns=[target])
    y = train_data[target]
    pipe = rebuild_best_pipeline(study, build_preprocessor(X), REGRESSOR_SPACE)
    pipe.fit(X, y)
    return pipe
def load_train_data():
    train_path = resolve_path(PARAMS["data"]["train_path"])
    logger.info("Reading training data from %s", train_path)
    data = pd.read_csv(train_path)
    drop = PARAMS["data"].get("drop_columns", [])
    missing = [c for c in drop if c not in data.columns]
    if missing:
        logger.warning("drop_columns not present in training data: %s", missing)
    data = data.drop(columns=[c for c in drop if c in data.columns])
    target = PARAMS["regression"]["target"]
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' not found in training data")
    before = len(data)
    data = data.dropna(subset=[target])
    if len(data) != before:
        logger.warning("Dropped %d rows with missing target", before - len(data))
    return data
def register_best_model(model_info, run_id, mlflow_cfg, study, metric_name):
    name = mlflow_cfg.get("registered_model_name", "cab_price_model")
    alias = mlflow_cfg.get("model_alias", "champion")
    client = MlflowClient()
    version = getattr(model_info, "registered_model_version", None)
    if version is None:
        version = max(int(v.version) for v in client.search_model_versions(f"name='{name}'"))
    version = str(version)
    client.set_registered_model_alias(name, alias, version)
    tags = {"run_id": run_id, "best_model": str(study.best_params.get("model")), f"best_cv_{metric_name}": str(study.best_value), "seed": str(SEED)}
    for k, v in tags.items():
        client.set_model_version_tag(name, version, k, v)
    mlflow.set_tags({"registered_model_name": name, "registered_model_version": version, "registered_model_alias": alias})
    logger.info("Registered model %s version %s with alias %s", name, version, alias)
    return name, version
def main():
    cfg = PARAMS["regression"]
    setup_logging(resolve_path(cfg.get("log_path", "logs/train.log")))
    mlflow_cfg = setup_mlflow()
    train_data = load_train_data()
    target = cfg["target"]
    with mlflow.start_run(run_name=mlflow_cfg.get("train_run_name", "exp1")) as run:
        mlflow.set_tags({"stage": "train", "task": "regression", "target": target})
        mlflow.log_params({"seed": SEED, "n_trials": cfg["n_trials"], "cv_splits": cfg["cv_splits"], "scoring": cfg["scoring"], "n_train_rows": len(train_data)})
        log_project_files()
        train_csv = resolve_path(PARAMS["data"]["train_path"])
        log_dataset(train_data, train_csv, name="train", context="training", target=target)
        study = regression_tuning(train_data)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric(f"best_cv_{cfg['scoring']}", study.best_value)
        for t in study.trials:
            if t.state == optuna.trial.TrialState.COMPLETE:
                mlflow.log_metric("trial_cv_score", t.value, step=t.number)
        model_path = resolve_path(cfg["model_path"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        models_dir = resolve_path(cfg.get("models_dir", model_path.parent / "all_models"))
        index = log_all_models(study, train_data, target, cfg["scoring"], models_dir)
        index_path = resolve_path(mlflow_cfg.get("models_index_path", "reports/all_models.json"))
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(index, indent=2, default=str))
        mlflow.log_artifact(str(index_path), "reports")
        model = fit_best_regressor(study, train_data)
        joblib.dump(model, model_path)
        logger.info("Saved model to %s", model_path)
        X = train_data.drop(columns=[target])
        sample = X.head(100)
        signature = infer_signature(sample, model.predict(sample))
        reg_name = mlflow_cfg.get("registered_model_name", "cab_price_model")
        model_info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle", signature=signature, input_example=X.head(5), registered_model_name=reg_name)
        register_best_model(model_info, run.info.run_id, mlflow_cfg, study, cfg["scoring"])
        summary_path = resolve_path(cfg["summary_path"])
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps({f"best_cv_{cfg['scoring']}": study.best_value, "best_params": study.best_params, "n_trials": len(study.trials)}, indent=2, default=str))
        mlflow.log_artifact(str(summary_path), "reports")
        run_id_path = resolve_path(mlflow_cfg.get("run_id_path", "reports/mlflow_run_id.txt"))
        run_id_path.parent.mkdir(parents=True, exist_ok=True)
        run_id_path.write_text(run.info.run_id)
        mlflow.log_artifact(str(run_id_path), "reports")
        logger.info("Training finished. Run id: %s", run.info.run_id)
        log_file = resolve_path(cfg.get("log_path", "logs/train.log"))
        if log_file.exists():
            mlflow.log_artifact(str(log_file), "logs")
if __name__ == "__main__":
    main()