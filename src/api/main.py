import sys
from pathlib import Path

# Ajoute le répertoire racine du projet au sys.path pour permettre l'importation des modules src.

ROOT_DIR = Path(__file__).resolve().parents[2]

if(str(ROOT_DIR) not in sys.path):
    sys.path.insert(0, str(ROOT_DIR))

import os
import time
import yaml
import pickle
import uvicorn
import psycopg2
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from fastapi.responses import RedirectResponse
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import Counter, Histogram, CollectorRegistry, generate_latest, CONTENT_TYPE_LATEST

from src.models.predict import IssueTimePredictor


# Charge les variables d'environnement depuis le fichier .env.
load_dotenv()

# Charge la configuration depuis le fichier config.yaml.

CONFIG_PATH = "config/config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

# Correspondance entre le nom exposé dans l'API et la clé dans config.yaml -> paths.
MODEL_REGISTRY_PATHS = {
    "best": CONFIG["paths"]["best_model_output"],
    "baseline_median": CONFIG["paths"]["baseline_median_model_output"],
    "ridge": CONFIG["paths"]["ridge_model_output"],
    "random_forest": CONFIG["paths"]["random_forest_model_output"],
    "lightgbm_huber": CONFIG["paths"]["lightgbm_huber_model_output"],
    "lightgbm_l1": CONFIG["paths"]["lightgbm_l1_model_output"],
    "lightgbm_regularized": CONFIG["paths"]["lightgbm_regularized_model_output"],
}

# --- Métriques Prometheus (registre isolé pour éviter DuplicateTimeseries sous Windows) ---
PROMETHEUS_REGISTRY = CollectorRegistry()

PREDICTION_COUNTER = Counter(
    "github_issue_predictions_total",
    "Nombre total de prédictions effectuées",
    ["author_association", "model_name", "status"],
    registry=PROMETHEUS_REGISTRY
)
PREDICTION_LATENCY = Histogram(
    "github_issue_prediction_duration_seconds",
    "Temps d'exécution de l'inférence (NLP + Modèle ML) en secondes",
    registry=PROMETHEUS_REGISTRY
)
PREDICTED_HOURS_HIST = Histogram(
    "github_issue_predicted_hours",
    "Distribution des temps de résolution prédits en heures",
    buckets=[1, 6, 12, 24, 48, 72, 168, 336, 720],
    registry=PROMETHEUS_REGISTRY
)

ml_state = {}


def get_db_connection():
    return psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        sslmode="require"
    )


def init_predictions_table():
    """Crée la table predictions_log si elle n'existe pas encore (pour le suivi et le Data Drift)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions_log (
            id SERIAL PRIMARY KEY,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            source VARCHAR(50) DEFAULT 'api',
            model_name VARCHAR(50) DEFAULT 'best',
            title TEXT NOT NULL,
            body TEXT,
            author_association VARCHAR(50),
            text_length INTEGER,
            predicted_hours FLOAT NOT NULL
        );
    """)
    conn.commit()
    cursor.close()
    conn.close()


def log_prediction_to_db(
    title: str,
    body: str,
    author_association: str,
    predicted_hours: float,
    model_name: str = "best",
    source: str = "api"
):
    """Enregistre la requête et la prédiction dans PostgreSQL."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        full_length = len(f"{title} {body}".strip())
        cursor.execute(
            """
            INSERT INTO predictions_log (source, model_name, title, body, author_association, text_length, predicted_hours)
            VALUES (%s, %s, %s, %s, %s, %s, %s);
            """,
            (source, model_name, title, body, author_association, full_length, predicted_hours)
        )
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"[Warning] Échec du logging PostgreSQL : {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Initialisation de la table predictions_log et chargement des modèles...")
    init_predictions_table()

    # Charge une seule instance de IssueTimePredictor (pour partager le modèle NLP en mémoire).
    base_predictor = IssueTimePredictor()
    loaded_regressors = {}

    for model_key, model_path in MODEL_REGISTRY_PATHS.items():
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                loaded_regressors[model_key] = pickle.load(f)
            print(f"  [OK] Modèle '{model_key}' chargé depuis {model_path}")
        else:
            print(f"  [Skip] Modèle '{model_key}' introuvable ({model_path})")

    ml_state["predictor"] = base_predictor
    ml_state["models"] = loaded_regressors
    print("API prête à recevoir des requêtes !")
    yield
    ml_state.clear()


app = FastAPI(
    title=CONFIG["project"]["name"],
    description="API MLOps de prédiction du temps de résolution d'une issue GitHub (NLP Multilingue + Modèles ML au choix).",
    version=CONFIG["project"]["version"],
    lifespan=lifespan
)


class IssueRequest(BaseModel):
    title: str = Field(..., min_length=3, json_schema_extra={"example": "Crash when connecting to PostgreSQL"})
    body: str = Field(default="", json_schema_extra={"example": "Unhandled Segmentation Fault when SSL mode is verify-full."})
    author_association: Literal[
        "COLLABORATOR", "CONTRIBUTOR", "MEMBER", "NONE", "OWNER"
    ] = Field(default="NONE", json_schema_extra={"example": "CONTRIBUTOR"})
    model_name: Literal[
        "best",
        "baseline_median",
        "ridge",
        "random_forest",
        "lightgbm_huber",
        "lightgbm_l1",
        "lightgbm_regularized"
    ] = Field(default="best", json_schema_extra={"example": "best"})


class PredictionResponse(BaseModel):
    model_used: str
    estimated_hours: float
    estimated_days: float
    author_association: str


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check():
    loaded = list(ml_state.get("models", {}).keys())
    return {
        "status": "healthy" if loaded else "degraded",
        "loaded_models": loaded
    }


@app.get("/models")
def list_models():
    """Retourne la liste des modèles ML disponibles pour l'inférence."""
    return {
        "default": "best",
        "available_models": list(ml_state.get("models", {}).keys())
    }


@app.get("/metrics")
def metrics():
    """Endpoint exposé pour le scraping Prometheus."""
    return Response(content=generate_latest(PROMETHEUS_REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict_resolution_time(issue: IssueRequest):
    predictor = ml_state.get("predictor")
    models_dict = ml_state.get("models", {})

    if not predictor or not models_dict:
        PREDICTION_COUNTER.labels(
            author_association=issue.author_association,
            model_name=issue.model_name,
            status="error"
        ).inc()
        raise HTTPException(status_code=503, detail="Aucun modèle chargé en mémoire.")

    selected_regressor = models_dict.get(issue.model_name)
    if selected_regressor is None:
        PREDICTION_COUNTER.labels(
            author_association=issue.author_association,
            model_name=issue.model_name,
            status="error"
        ).inc()
        raise HTTPException(
            status_code=404,
            detail=f"Le modèle '{issue.model_name}' n'est pas disponible. Modèles chargés : {list(models_dict.keys())}"
        )

    start_time = time.perf_counter()

    # Injecte le régresseur choisi par l'utilisateur dans le prédicteur NLP partagé.
    predictor.ml_model = selected_regressor
    hours = predictor.predict(
        title=issue.title,
        body=issue.body,
        author_association=issue.author_association
    )

    duration = time.perf_counter() - start_time

    # Mise à jour des métriques Prometheus
    PREDICTION_LATENCY.observe(duration)
    PREDICTED_HOURS_HIST.observe(hours)
    PREDICTION_COUNTER.labels(
        author_association=issue.author_association,
        model_name=issue.model_name,
        status="success"
    ).inc()

    # Sauvegarde en base pour le monitoring de Data Drift
    log_prediction_to_db(
        title=issue.title,
        body=issue.body,
        author_association=issue.author_association,
        predicted_hours=hours,
        model_name=issue.model_name,
        source="api"
    )

    return PredictionResponse(
        model_used=issue.model_name,
        estimated_hours=round(hours, 2),
        estimated_days=round(hours / 24, 2),
        author_association=issue.author_association
    )


if(__name__ == "__main__"):
    uvicorn.run(
        app,
        host=CONFIG["api"]["host"],
        port=CONFIG["api"]["port"],
        reload=False
    )