"""
Expérimentation : compare plusieurs modèles et trace chaque essai dans MLflow.
Lancement (depuis la racine) : python -m src.models.experiment
"""
import os
import subprocess

import mlflow
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split

from src.models.train import load_data_and_features


def log_target(model):
    # Apprend sur log(1 + heures) mais prédit en heures : predict.py reste inchangé.
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def lgbm(**params):
    base = dict(n_estimators=150, learning_rate=0.03, max_depth=5, random_state=42, verbosity=-1)
    return LGBMRegressor(**{**base, **params})


# Un essai = un nom + un modèle. Ajoutez vos idées ici.
CANDIDATES = {
    "baseline_mediane": DummyRegressor(strategy="median"),
    "ridge_log": log_target(Ridge(alpha=1.0)),
    "lgbm_actuel": lgbm(),
    "lgbm_log": log_target(lgbm()),
    "lgbm_log_regularise": log_target(lgbm(max_depth=3, num_leaves=7, min_child_samples=30, reg_lambda=1.0)),
    "lgbm_l1": lgbm(objective="mae"),
    "randomForestRegressor": RandomForestRegressor(n_estimators=150, max_depth=12, n_jobs=-1, random_state=42),
}

SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "medae": "neg_median_absolute_error",
}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "inconnu"


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("issue-resolution-time")

    X, y = load_data_and_features()
    # Même découpage que train.py. Le test n'est pas utilisé pour choisir le modèle.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in CANDIDATES.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tag("git_commit", git_commit())
            mlflow.log_params({"modele": name, "n_issues": len(y), "n_features": X.shape[1]})
            mlflow.log_params({k: str(v)[:250] for k, v in model.get_params().items()})

            scores = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING)
            for metric in SCORING:
                values = -scores[f"test_{metric}"]
                mlflow.log_metric(f"cv_{metric}", values.mean())
                mlflow.log_metric(f"cv_{metric}_std", values.std())

            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            mlflow.log_metrics({
                "test_mae": mean_absolute_error(y_test, pred),
                "test_rmse": root_mean_squared_error(y_test, pred),
                "test_medae": median_absolute_error(y_test, pred),
            })
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
            print(f"{name:22s} cv_mae={-scores['test_mae'].mean():.1f} h")


if(__name__ == "__main__"):
    main()