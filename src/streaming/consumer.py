"""
Consumer Kafka : ingestion + features.

Pour chaque issue lue dans `github.issues.raw` :
  1. nettoie le texte et calcule l'embedding (384-d), comme à l'entraînement ;
  2. écrit l'issue et son embedding dans la table `issues` (PostgreSQL / Azure).

Lancement (depuis la racine du projet) :
  python -m src.streaming.consumer
"""
import os
import json
import signal

import psycopg2
from dotenv import load_dotenv
from confluent_kafka import Consumer, KafkaError

# Modèle NLP déjà en cache : évite les appels à huggingface.co (lents si réseau filtré).
# À définir avant le premier chargement de sentence_transformers.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src.features.text import build_full_text, load_embedder, embed, to_pgvector


load_dotenv()

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_ISSUES = os.getenv("KAFKA_TOPIC_ISSUES", "github.issues.raw")
CONSUMER_GROUP = os.getenv("KAFKA_CONSUMER_GROUP", "issue-ingestion")

running = True


def stop_handler(signum, frame):
    global running
    running = False


#
# Connexion PostgreSQL. Les keepalives évitent qu'Azure coupe une connexion inactive.
#
def connect():
    return psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        sslmode=os.getenv("DB_SSLMODE", "require"),
        connect_timeout=10,
        keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=5
    )


#
# Insère l'issue avec son embedding. Si l'issue existe déjà (rejeu), on complète
# seulement l'embedding s'il manquait. Retourne True si c'est une nouvelle issue.
#
def save_issue(conn, issue: dict, embedding):
    with conn.cursor() as cursor:
        cursor.execute("""
        INSERT INTO issues (
            issue_id, repo_name, title, body_clean, author_association,
            labels, created_at, closed_at, state_reason, title_body_embedding
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT (issue_id) DO UPDATE
        SET title_body_embedding = COALESCE(issues.title_body_embedding, EXCLUDED.title_body_embedding)
        RETURNING (xmax = 0) AS inserted;
        """, (
            issue["issue_id"], issue["repo_name"], issue["title"],
            issue.get("body") or "",                      # texte brut, comme collect_issues.py
            issue.get("author_association") or "NONE",
            issue.get("labels") or [], issue["created_at"],
            issue.get("closed_at"), issue.get("state_reason"),
            to_pgvector(embedding)
        ))
        inserted = cursor.fetchone()[0]
    conn.commit()
    return inserted


def run_consumer():
    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    print("Chargement du modèle d'embedding...")
    model = load_embedder()

    print("Connexion à PostgreSQL...")
    conn = connect()

    consumer = Consumer({
        "bootstrap.servers": KAFKA_BOOTSTRAP,
        "group.id": CONSUMER_GROUP,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False   # Offset validé après traitement.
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
                full_text = build_full_text(issue["title"], issue.get("body"))
                embedding = embed(model, [full_text])[0]
            except Exception as e:
                print(f"[ERREUR] Message ignoré (offset {msg.offset()}) : {e}")
                consumer.commit(message=msg, asynchronous=False)
                continue

            # 2 tentatives : la 2e repart sur une connexion Azure neuve si la première a été coupée.
            for attempt in (1, 2):
                try:
                    inserted = save_issue(conn, issue, embedding)
                    statut = "NOUVELLE" if inserted else "déjà en base (embedding vérifié)"
                    print(f"[{issue['repo_name']}] #{issue['issue_id']} -> {statut} | {issue['title'][:50]}")
                    break
                except (psycopg2.OperationalError, psycopg2.InterfaceError) as e:
                    print(f"[DB] Connexion perdue ({e}), reconnexion...")
                    conn = connect()
                except Exception as e:
                    conn.rollback()
                    print(f"[ERREUR] Issue ignorée (offset {msg.offset()}) : {e}")
                    break

            consumer.commit(message=msg, asynchronous=False)

    finally:
        print("\nArrêt du consumer...")
        consumer.close()
        conn.close()


if(__name__ == "__main__"):
    run_consumer()