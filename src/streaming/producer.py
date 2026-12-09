"""
Producer Kafka : publie des issues GitHub dans le topic `github.issues.raw`.

Modes :
  live : interroge GitHub en boucle (même requête que collect_issues.py + closed:>date)
         et publie les issues nouvellement fermées.
  db   : rejoue des issues déjà présentes dans PostgreSQL (démo reproductible, sans GitHub).

Lancement (depuis la racine) :
  python -m src.streaming.producer --mode live
  python -m src.streaming.producer --mode db --limit 50 --delay 1
"""
import os
import json
import time
import argparse
from datetime import datetime, timedelta, timezone

import psycopg2
from dotenv import load_dotenv
from github import Github, Auth, RateLimitExceededException
from confluent_kafka import Producer


load_dotenv()

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_ISSUES = os.getenv("KAFKA_TOPIC_ISSUES", "github.issues.raw")

# Même requête que collect_issues.py.
BASE_QUERY = os.getenv("STREAM_BASE_QUERY", "is:issue is:closed label:bug stars:>150")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SECONDS", "60"))
LOOKBACK_HOURS = int(os.getenv("STREAM_LOOKBACK_HOURS", "24"))


def as_utc(dt):
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def delivery_report(err, msg):
    if(err is not None):
        print(f"  [ERREUR] Livraison échouée : {err}")


# Clé = nom du dépôt : les issues d'un même dépôt restent dans la même partition.
def send_issue(producer, message: dict):
    producer.produce(TOPIC_ISSUES, key=message["repo_name"], value=json.dumps(message), callback=delivery_report)
    producer.poll(0)


# Mêmes champs que la table issues (body = texte brut, nettoyé ensuite par le consumer).
def issue_to_message(issue) -> dict:
    return {
        "issue_id": issue.id,
        "repo_name": "/".join(issue.repository_url.split("/")[-2:]),
        "title": issue.title,
        "body": issue.body or "",
        "author_association": issue.author_association,
        "labels": [label.name for label in issue.labels],
        "created_at": as_utc(issue.created_at).isoformat(),
        "closed_at": as_utc(issue.closed_at).isoformat() if issue.closed_at else None,
        "state_reason": issue.state_reason
    }


#
# Mode live : flux continu des issues nouvellement fermées.
#
def stream_live(producer):
    github = Github(auth=Auth.Token(os.getenv("GITHUB_TOKEN")), timeout=15, per_page=100)
    last_seen = datetime.now(timezone.utc) - timedelta(hours=LOOKBACK_HOURS)

    print(f"[live] \"{BASE_QUERY}\" | toutes les {POLL_INTERVAL}s | départ : -{LOOKBACK_HOURS}h")

    while True:
        query = f"{BASE_QUERY} closed:>{last_seen.strftime('%Y-%m-%dT%H:%M:%SZ')}"
        newest = last_seen
        sent = 0

        try:
            for issue in github.search_issues(query=query, sort="updated", order="asc"):
                if(issue.pull_request is not None):
                    continue

                send_issue(producer, issue_to_message(issue))
                sent += 1

                if(issue.closed_at and as_utc(issue.closed_at) > newest):
                    newest = as_utc(issue.closed_at)

            producer.flush()
            # La date n'avance qu'une fois la recherche terminée : pas de trou en cas d'interruption.
            last_seen = newest
            print(f"  {datetime.now().strftime('%H:%M:%S')} - {sent} issue(s) publiée(s)")

        except RateLimitExceededException:
            print("Limite de requêtes GitHub atteinte, pause de 60 secondes...")
            time.sleep(60)
            continue

        time.sleep(POLL_INTERVAL)


#
# Mode db : rejoue des issues déjà stockées dans PostgreSQL.
#
def stream_from_db(producer, limit: int, delay: float):
    conn = psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        sslmode=os.getenv("DB_SSLMODE", "require")
    )
    with conn.cursor() as cursor:
        cursor.execute("""
            SELECT issue_id, repo_name, title, body_clean, author_association, labels, created_at, closed_at, state_reason
            FROM issues
            WHERE closed_at IS NOT NULL
            ORDER BY RANDOM()
            LIMIT %s;
        """, (limit,))
        rows = cursor.fetchall()
    conn.close()

    print(f"[db] {len(rows)} issues rejouées | 1 issue toutes les {delay}s")

    for row in rows:
        send_issue(producer, {
            "issue_id": row[0],
            "repo_name": row[1],
            "title": row[2],
            "body": row[3] or "",
            "author_association": row[4],
            "labels": row[5] or [],
            "created_at": row[6].isoformat(),
            "closed_at": row[7].isoformat() if row[7] else None,
            "state_reason": row[8]
        })
        print(f"  -> issue {row[0]} ({row[1]})")
        time.sleep(delay)

    producer.flush()
    print("\nReplay terminé.")


if(__name__ == "__main__"):
    parser = argparse.ArgumentParser(description="Producer Kafka d'issues GitHub")
    parser.add_argument("--mode", choices=["live", "db"], default="live")
    parser.add_argument("--limit", type=int, default=100, help="Nb d'issues (mode db)")
    parser.add_argument("--delay", type=float, default=1.0, help="Secondes entre 2 issues (mode db)")
    args = parser.parse_args()

    kafka_producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP})

    try:
        if(args.mode == "live"):
            stream_live(kafka_producer)
        else:
            stream_from_db(kafka_producer, args.limit, args.delay)
    except KeyboardInterrupt:
        print("\nArrêt demandé par l'utilisateur.")
    finally:
        kafka_producer.flush()