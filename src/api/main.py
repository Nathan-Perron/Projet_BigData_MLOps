import os
import time
import psycopg2
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from src.models.predict import IssueTimePredictor


# Charge les variables d'environnement depuis le fichier .env.
load_dotenv()

# --- Métriques Prometheus ---
PREDICTION_COUNTER = Counter(
    "github_issue_predictions_total",
    "Nombre total de prédictions effectuées",
    ["author_association", "status"]
)
PREDICTION_LATENCY = Histogram(
    "github_issue_prediction_duration_seconds",
    "Temps d'exécution de l'inférence (NLP + Modèle ML) en secondes"
)
PREDICTED_HOURS_HIST = Histogram(
    "github_issue_predicted_hours",
    "Distribution des temps de résolution prédits en heures",
    buckets=[1, 6, 12, 24, 48, 72, 168, 336, 720]
)

ml_models = {}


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


def log_prediction_to_db(title: str, body: str, author_association: str, predicted_hours: float, source: str = "api"):
    """Enregistre la requête et la prédiction dans PostgreSQL."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        full_length = len(f"{title} {body}".strip())
        cursor.execute(
            """
            INSERT INTO predictions_log (source, title, body, author_association, text_length, predicted_hours)
            VALUES (%s, %s, %s, %s, %s, %s);
            """,
            (source, title, body, author_association, full_length, predicted_hours)
        )
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"[Warning] Échec du logging PostgreSQL : {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Initialisation de la table predictions_log et chargement du modèle...")
    init_predictions_table()
    ml_models["predictor"] = IssueTimePredictor()
    print("API prête à recevoir des requêtes !")
    yield
    ml_models.clear()


app = FastAPI(
    title="GitHub Issue Resolution Time API",
    description="API MLOps de prédiction du temps de résolution d'une issue GitHub (NLP Multilingue + LightGBM).",
    version="1.0.0",
    lifespan=lifespan
)


class IssueRequest(BaseModel):
    title: str = Field(..., min_length=3, json_schema_extra={"example": "Crash when connecting to PostgreSQL"})
    body: str = Field(default="", json_schema_extra={"example": "Unhandled Segmentation Fault when SSL mode is verify-full."})
    author_association: Literal[
        "COLLABORATOR", "CONTRIBUTOR", "MEMBER", "NONE", "OWNER"
    ] = Field(default="NONE", json_schema_extra={"example": "CONTRIBUTOR"})


class PredictionResponse(BaseModel):
    estimated_hours: float
    estimated_days: float
    author_association: str


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": "predictor" in ml_models}


@app.get("/metrics")
def metrics():
    """Endpoint exposé pour le scraping Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict_resolution_time(issue: IssueRequest):
    predictor = ml_models.get("predictor")
    if not predictor:
        PREDICTION_COUNTER.labels(author_association=issue.author_association, status="error").inc()
        raise HTTPException(status_code=503, detail="Modèle non chargé en mémoire.")

    start_time = time.perf_counter()
    hours = predictor.predict(
        title=issue.title,
        body=issue.body,
        author_association=issue.author_association
    )
    duration = time.perf_counter() - start_time

    # Mise à jour des métriques Prometheus
    PREDICTION_LATENCY.observe(duration)
    PREDICTED_HOURS_HIST.observe(hours)
    PREDICTION_COUNTER.labels(author_association=issue.author_association, status="success").inc()

    # Sauvegarde en base pour le monitoring de Data Drift
    log_prediction_to_db(issue.title, issue.body, issue.author_association, hours, source="api")

    return PredictionResponse(
        estimated_hours=round(hours, 2),
        estimated_days=round(hours / 24, 2),
        author_association=issue.author_association
    )