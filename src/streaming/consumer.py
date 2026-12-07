"""
Étape C - Consumer Kafka.

Pour chaque issue lue dans `github.issues.raw` :
  1. l'insère dans la table `issues` de PostgreSQL (Azure) -> ingestion ;
  2. prédit le temps de résolution avec le modèle LightGBM ;
  3. enregistre la prédiction dans `predictions_log` (avec le temps réel
     `actual_hours`, connu car l'issue est déjà fermée) ;
  4. republie le résultat dans le topic `github.issues.predictions`.

Lancement (depuis la racine du projet) :
  python -m src.streaming.consumer
"""
import os
import json
import signal
from datetime import datetime, timezone

import psycopg2
from dotenv import load_dotenv
from confluent_kafka import Consumer, Producer, KafkaError

from src.features.cleaning import clean_text
from src.models.predict import IssueTimePredictor


load_dotenv()

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_ISSUES = os.getenv("KAFKA_TOPIC_ISSUES", "github.issues.raw")
TOPIC_PREDICTIONS = os.getenv("KAFKA_TOPIC_PREDICTIONS", "github.issues.predictions")
CONSUMER_GROUP = os.getenv("KAFKA_CONSUMER_GROUP", "issue-scoring")

running = True


def stop_handler(signum, frame):
    global running
    running = False


#
# Connexion à PostgreSQL (Azure) + création de predictions_log si besoin.
#
def get_db_connection():
    conn = psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        sslmode="require"
    )

    with conn.cursor() as cursor:
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions_log (
            id SERIAL PRIMARY KEY,
            issue_id BIGINT NOT NULL,
            repo_name VARCHAR(255),
            title TEXT,
            author_association VARCHAR(50),
            title_length INT,
            body_length INT,
            predicted_hours DOUBLE PRECISION NOT NULL,
            actual_hours DOUBLE PRECISION,
            source VARCHAR(20) DEFAULT 'stream',
            predicted_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        """)
        # Au cas où la table existerait déjà sans cette colonne.
        cursor.execute("ALTER TABLE predictions_log ADD COLUMN IF NOT EXISTS actual_hours DOUBLE PRECISION;")
    conn.commit()

    return conn


#
# Temps de résolution réel en heures (None si l'issue n'est pas fermée).
#
def compute_actual_hours(created_at, closed_at):
    if(not created_at or not closed_at):
        return None

    delta = datetime.fromisoformat(closed_at) - datetime.fromisoformat(created_at)
    return delta.total_seconds() / 3600


#
# Traite un message : insertion issue -> prédiction -> log -> publication Kafka.
#
def process_message(issue: dict, predictor, db_conn, result_producer):
    title = issue["title"]
    raw_body = issue.get("body") or ""
    association = issue.get("author_association") or "NONE"

    # Même nettoyage qu'à l'entraînement (cleaning.py).
    body = clean_text(raw_body)
    predicted_hours = predictor.predict(title, body, association)
    actual_hours = compute_actual_hours(issue.get("created_at"), issue.get("closed_at"))

    with db_conn.cursor() as cursor:
        # 1. Ingestion dans la table issues (comme collect_issues.py).
        cursor.execute("""
        INSERT INTO issues (
            issue_id, repo_name, title, body_clean, author_association,
            labels, created_at, closed_at, state_reason
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (issue_id) DO NOTHING;
        """, (
            issue["issue_id"], issue["repo_name"], title, raw_body, association,
            issue.get("labels") or [], issue["created_at"],
            issue.get("closed_at"), issue.get("state_reason")
        ))

        # 2. Log de la prédiction (alimente le drift + l'évaluation continue).
        cursor.execute("""
        INSERT INTO predictions_log (
            issue_id, repo_name, title, author_association,
            title_length, body_length, predicted_hours, actual_hours, source
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'stream');
        """, (
            issue["issue_id"], issue["repo_name"], title, association,
            len(title), len(body), predicted_hours, actual_hours
        ))
    db_conn.commit()

    result = {
        "issue_id": issue["issue_id"],
        "repo_name": issue["repo_name"],
        "title": title,
        "predicted_hours": round(predicted_hours, 2),
        "actual_hours": round(actual_hours, 2) if actual_hours is not None else None,
        "scored_at": datetime.now(timezone.utc).isoformat()
    }
    result_producer.produce(TOPIC_PREDICTIONS, key=issue["repo_name"], value=json.dumps(result))
    result_producer.poll(0)

    reel = f" | réel {actual_hours:.1f} h" if actual_hours is not None else ""
    print(f"[{issue['repo_name']}] #{issue['issue_id']} -> prédit {predicted_hours:.1f} h{reel} | {title[:50]}")


def run_consumer():
    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    predictor = IssueTimePredictor()
    db_conn = get_db_connection()
    result_producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP})

    consumer = Consumer({
        "bootstrap.servers": KAFKA_BOOTSTRAP,
        "group.id": CONSUMER_GROUP,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False   # Offset validé APRES traitement (at-least-once).
    })
    consumer.subscribe([TOPIC_ISSUES])

    print(f"Consumer démarré | topic : {TOPIC_ISSUES} | groupe : {CONSUMER_GROUP} | Ctrl+C pour arrêter\n")

    try:
        while running:
            msg = consumer.poll(1.0)

            if(msg is None):
                continue

            if(msg.error()):
                if(msg.error().code() != KafkaError._PARTITION_EOF):
                    print(f"[ERREUR Kafka] {msg.error()}")
                continue

            try:
                issue = json.loads(msg.value().decode("utf-8"))
                process_message(issue, predictor, db_conn, result_producer)
            except Exception as e:
                db_conn.rollback()
                print(f"[ERREUR] Message ignoré (offset {msg.offset()}) : {e}")

            consumer.commit(message=msg, asynchronous=False)

    finally:
        print("\nArrêt du consumer...")
        consumer.close()
        result_producer.flush()
        db_conn.close()


if(__name__ == "__main__"):
    run_consumer()
