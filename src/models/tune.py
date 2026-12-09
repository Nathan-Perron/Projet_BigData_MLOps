import sys
from pathlib import Path

# Ajoute le répertoire racine du projet au sys.path pour permettre l'importation des modules src.

ROOT_DIR = Path(__file__).resolve().parents[2]

if(str(ROOT_DIR) not in sys.path):
    sys.path.insert(0, str(ROOT_DIR))

import yaml
import optuna
import numpy as np
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor, early_stopping
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import median_absolute_error, root_mean_squared_error

from src.models.train import load_data_and_features, CONFIG


# Permet de réduire la verbosité des messages d'Optuna pour ne pas encombrer la sortie avec des avertissements.
optuna.logging.set_verbosity(optuna.logging.WARNING)


# Créer le score pour évaluer les modèles sur la validation croisée en combinant la MdAE et la RMSLE.
def compute_score(y_true, y_true_log, y_pred_log):
    y_pred = np.maximum(0.0, np.expm1(y_pred_log))
    mdae = median_absolute_error(y_true, y_pred)
    rmsle = root_mean_squared_error(y_true_log, y_pred_log)
    return float(mdae + 10.0 * rmsle)


# Formate les hyperparamètres pour l'affichage et l'exportation dans config.yaml.
def format_parameters(parameters, extra = None):
    clean_parameters = {key : round(value, 5) if isinstance(value, float) else value for key, value in parameters.items()}

    if(extra):
        clean_parameters.update(extra)

    return clean_parameters


# Optimise tous les modèles candidats en utilisant Optuna avec validation croisée (5-Fold CV).
def tune_all_models(n_trials_ridge = 50, n_trials_rf = 40, n_trials_lgbm = 80, n_splits = 5):
    cache_path = CONFIG["paths"]["features_cache"]

    print(f"Chargement des features depuis le cache local : {cache_path}")

    cached_data = np.load(cache_path)
    X, y = cached_data["X"], cached_data["y"]

    print(f"Dataset prêt : {X.shape[0]} issues et {X.shape[1]} caractéristiques")

    train_cfg = CONFIG["training"]
    random_state = train_cfg["random_state"]

    # Découpe les données en Train (70%), Dev (15%) et Test (15%) selon config.yaml.
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=train_cfg["train_test_split_ratio"], random_state=random_state)
    X_dev, _, y_dev, _ = train_test_split(X_temp, y_temp, test_size=train_cfg["dev_test_split_ratio"], random_state=random_state)

    # Regroupe Train et Dev (85 % des données) pour la validation croisée (X_test reste totalement vierge).
    X_cv = np.vstack((X_train, X_dev))
    y_cv = np.concatenate((y_train, y_dev)) 
    y_cv_log = np.log1p(y_cv)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    tuned_models = {
        "baseline_median": {"strategy": "median"},
    }
    
    scores = {}

    # Optimisation des hyperparamètres pour chaque modèle candidat en utilisant Optuna.

    # 1. Ridge
    def optimized_ridge(trial):
        alpha = trial.suggest_float("alpha", 1e-2, 500.0, log=True)
        fold_scores = []

        for train_idx, val_idx in kf.split(X_cv):
            model = Ridge(alpha=alpha, random_state=random_state)
            model.fit(X_cv[train_idx], y_cv_log[train_idx])
            fold_scores.append(compute_score(y_cv[val_idx], y_cv_log[val_idx], model.predict(X_cv[val_idx])))

        return float(np.mean(fold_scores))
    

    print(f"\n[1/5] Optimisation du modèle Ridge ({n_trials_ridge} itérations, {n_splits}-Fold Cross-Validation)...")

    scores_ridge = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    scores_ridge.optimize(optimized_ridge, n_trials=n_trials_ridge, show_progress_bar=True)
    tuned_models["ridge"] = format_parameters(scores_ridge.best_params)
    scores["Ridge"] = scores_ridge.best_value

    # 2. RandomForest
    def optimized_random_forest(trial):
        parameters = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
        }
        fold_scores = []

        for train_idx, val_idx in kf.split(X_cv):
            model = RandomForestRegressor(**parameters, n_jobs=-1, random_state=random_state)
            model.fit(X_cv[train_idx], y_cv_log[train_idx])
            fold_scores.append(compute_score(y_cv[val_idx], y_cv_log[val_idx], model.predict(X_cv[val_idx])))

        return float(np.mean(fold_scores))


    print(f"\n[2/5] Optimisation du modèle RandomForest ({n_trials_rf} itérations, {n_splits}-Fold Cross-Validation)...")

    scores_random_forest = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    scores_random_forest.optimize(optimized_random_forest, n_trials=n_trials_rf, show_progress_bar=True)
    tuned_models["random_forest"] = format_parameters(scores_random_forest.best_params)
    scores["RandomForest"] = scores_random_forest.best_value

    # 3. LightGBM_Huber
    def optimized_lightgbm_huber(trial):
        parameters = {
            "objective": "huber",
            "alpha": trial.suggest_float("alpha", 0.5, 2.0),
            "n_estimators": 800,
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        }
        fold_scores = []

        for train_idx, val_idx in kf.split(X_cv):
            model = LGBMRegressor(**parameters, random_state=random_state, n_jobs=-1, verbosity=-1)

            model.fit(
                X_cv[train_idx], y_cv_log[train_idx],
                eval_X=X_cv[val_idx],
                eval_y=y_cv_log[val_idx],
                callbacks=[early_stopping(stopping_rounds=train_cfg["early_stopping_rounds"], verbose=False)],
            )

            fold_scores.append(compute_score(y_cv[val_idx], y_cv_log[val_idx], model.predict(X_cv[val_idx])))

        return float(np.mean(fold_scores))


    print(f"\n[3/5] Optimisation du modèle LightGBM_Huber ({n_trials_lgbm} itérations, {n_splits}-Fold Cross-Validation)...")

    scores_lightgbm_huber = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    scores_lightgbm_huber.optimize(optimized_lightgbm_huber, n_trials=n_trials_lgbm, show_progress_bar=True)
    tuned_models["lightgbm_huber"] = format_parameters(scores_lightgbm_huber.best_params, {"objective": "huber", "n_estimators": 800})
    scores["LightGBM_Huber"] = scores_lightgbm_huber.best_value

    # 4. LightGBM_L1
    def optimized_lightgbm_l1(trial: optuna.Trial) -> float:
        parameters = {
            "objective": "mae",
            "n_estimators": 800,
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        }
        fold_scores = []

        for train_idx, val_idx in kf.split(X_cv):
            model = LGBMRegressor(**parameters, random_state=random_state, n_jobs=-1, verbosity=-1)

            model.fit(
                X_cv[train_idx], y_cv_log[train_idx],
                eval_X=X_cv[val_idx],
                eval_y=y_cv_log[val_idx],
                callbacks=[early_stopping(stopping_rounds=train_cfg["early_stopping_rounds"], verbose=False)],
            )

            fold_scores.append(compute_score(y_cv[val_idx], y_cv_log[val_idx], model.predict(X_cv[val_idx])))

        return float(np.mean(fold_scores))


    print(f"\n[4/5] Optimisation du modèle LightGBM_L1 ({n_trials_lgbm} itérations, {n_splits}-Fold Cross-Validation)...")
    
    scores_lightgbm_l1 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    scores_lightgbm_l1.optimize(optimized_lightgbm_l1, n_trials=n_trials_lgbm, show_progress_bar=True)
    tuned_models["lightgbm_l1"] = format_parameters(scores_lightgbm_l1.best_params, {"objective": "mae", "n_estimators": 800})
    scores["LightGBM_L1"] = scores_lightgbm_l1.best_value

    # 5. LightGBM_Regularized (arbres peu profonds + pénalisation L1/L2 + sous-échantillonnage)
    def optimized_lightgbm_regularized(trial: optuna.Trial) -> float:
        parameters = {
            "objective": "huber",
            "n_estimators": 800,
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.06, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 4),
            "num_leaves": trial.suggest_int("num_leaves", 4, 15),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 80),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.8),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
        fold_scores = []

        for train_idx, val_idx in kf.split(X_cv):
            model = LGBMRegressor(**parameters, random_state=random_state, n_jobs=-1, verbosity=-1)
            
            model.fit(
                X_cv[train_idx], y_cv_log[train_idx],
                eval_X=X_cv[val_idx],
                eval_y=y_cv_log[val_idx],
                callbacks=[early_stopping(stopping_rounds=train_cfg["early_stopping_rounds"], verbose=False)],
            )

            fold_scores.append(compute_score(y_cv[val_idx], y_cv_log[val_idx], model.predict(X_cv[val_idx])))

        return float(np.mean(fold_scores))


    print(f"\n[5/5] Optimisation du modèle LightGBM_Regularized ({n_trials_lgbm} itérations, {n_splits}-Fold Cross-Validation)...")
    scores_lightgbm_regularized = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    scores_lightgbm_regularized.optimize(optimized_lightgbm_regularized, n_trials=n_trials_lgbm, show_progress_bar=True)
    tuned_models["lightgbm_regularized"] = format_parameters(scores_lightgbm_regularized.best_params, {"objective": "huber", "n_estimators": 800})
    scores["LightGBM_Regularized"] = scores_lightgbm_regularized.best_value

    # Affiche un résumé des scores moyens obtenus en validation croisée pour chaque modèle et fournit un bloc prêt à être inséré dans config.yaml.

    print("\n" + "=" * 50)
    print(f"BILAN OPTUNA {n_splits}-FOLD Cross-Validation (Meilleur score moyen par modèle) :")

    for name, score in sorted(scores.items(), key=lambda x: x[1]):
        print(f"\t- {name:<20} : {score:.4f}")

    print("=" * 50)

    print("\nBloc prêt à insérer dans config/config.yaml :\n")
    print(yaml.dump({"models": tuned_models}, sort_keys=False))


if(__name__ == "__main__"):
    tune_all_models()