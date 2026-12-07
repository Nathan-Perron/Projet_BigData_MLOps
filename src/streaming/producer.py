"""
Étape C - Producer Kafka.

Reprend la logique de src/data/collect_issues.py (même requête GitHub), mais au
lieu d'écrire directement dans PostgreSQL, publie chaque issue dans le topic
Kafka `github.issues.raw`. C'est le consumer qui écrira ensuite dans Azure.

Trois modes :
  live     : flux continu. Interroge GitHub en boucle et publie les issues
             nouvellement FERMÉES (même requête que collect_issues + closed:>date).
  backfill : même parcours que collect_issues.py (created:<date, du plus récent
             au plus ancien), jusqu'à --limit issues.
  db       : rejoue des issues déjà présentes dans ta base Azure (pas d'appel
             GitHub, idéal pour une démo reproductible).

Exemples (depuis la racine du projet) :
  python -m src.streaming.producer --mode live
  python -m src.streaming.producer --mode backfill --limit 200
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
BASE_QUERY = os.getenv("STREAM_BASE_QUERY", "is:issue is:closed label:bug stars:>250")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SECONDS", "60"))
LOOKBACK_HOURS = int(os.getenv("STREAM_LOOKBACK_HOURS", "24"))


#
# Callback appelé par Kafka pour confirmer (ou non) la livraison d'un message.
#
def delivery_report(err, msg):
    if(err is not None):
        print(f"  [ERREUR] Livraison échouée : {err}")


#
# Envoie une issue (dict) dans Kafka. Clé = nom du dépôt : les issues d'un même
# dépôt vont dans la même partition.
#
def send_issue(producer, message: dict):
    producer.produce(
        TOPIC_ISSUES,
        key=message["repo_name"],
        value=json.dumps(message),
        callback=delivery_report
    )
    producer.poll(0)


#
# Convertit une issue PyGithub en message Kafka (mêmes champs que la table issues).
#
def issue_to_message(issue) -> dict:
    return {
        "issue_id": issue.id,
        "repo_name": "/".join(issue.repository_url.split("/")[-2:]),
        "title": issue.title,
        "body": issue.body or "",
        "author_association": issue.author_association,
        "labels": [label.name for label in issue.labels],
        "created_at": issue.created_at.isoformat(),
        "closed_at": issue.closed_at.isoformat() if issue.closed_at else None,
        "state_reason": issue.state_reason
    }


def get_github():
    return Github(auth=Auth.Token(os.getenv("GITHUB_TOKEN")), timeout=15, per_page=100)


#
# Mode live : flux continu des issues nouvellement fermées.
#
def stream_live(producer):
    github = get_github()
    last_seen = datetime.now(timezone.utc) - timedelta(hours=LOOKBACK_HOURS)
    already_sent = set()

    print(f"[live] \"{BASE_QUERY}\" | interrogation toutes les {POLL_INTERVAL}s | départ : -{LOOKBACK_HOURS}h")

    while True:
        since = last_seen.strftime("%Y-%m-%dT%H:%M:%SZ")
        query = f"{BASE_QUERY} closed:>{since}"
        sent = 0

        try:
            for issue in github.search_issues(query=query, sort="updated", order="asc"):
                if(issue.pull_request is not None or issue.id in already_sent):
                    continue

                send_issue(producer, issue_to_message(issue))
                already_sent.add(issue.id)
                sent += 1

                if(issue.closed_at and issue.closed_at > last_seen):
                    last_seen = issue.closed_at

            producer.flush()
            print(f"  {datetime.now().strftime('%H:%M:%S')} - {sent} nouvelle(s) issue(s) publiée(s)")

        except RateLimitExceededException:
            print("Limite de requêtes GitHub atteinte, pause de 60 secondes...")
            time.sleep(60)
            continue

        time.sleep(POLL_INTERVAL)


#
# Mode backfill : même parcours que collect_issues.py, mais vers Kafka.
#
def stream_backfill(producer, limit: int):
    github = get_github()
    processed = 0
    last_date = None

    print(f"[backfill] {limit} issues via : \"{BASE_QUERY}\"")

    while(processed < limit):
        search_query = f"{BASE_QUERY} created:<{last_date}" if last_date else BASE_QUERY
        issues = github.search_issues(query=search_query, sort="created", order="desc")

        try:
            for issue in issues:
                if(processed >= limit):
                    break

                if(issue.pull_request is not None):
                    continue

                send_issue(producer, issue_to_message(issue))
                processed += 1
                last_date = issue.created_at.strftime("%Y-%m-%dT%H:%M:%SZ")

                if(processed % 50 == 0):
                    producer.flush()
                    print(f"  -> {processed}/{limit} issues publiées...")

        except RateLimitExceededException:
            producer.flush()
            print("Limite de requêtes atteinte, pause de 60 secondes...")
            time.sleep(60)

    producer.flush()
    print(f"\nBackfill terminé : {processed} issues publiées.")


#
# Mode db : rejoue des issues déjà stockées dans PostgreSQL (Azure).
#
def stream_from_db(producer, limit: int, delay: float):
    conn = psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        sslmode="require"
    )
    cursor = conn.cursor()
    cursor.execute("""
        SELECT issue_id, repo_name, title, body_clean, author_association,
               labels, created_at, closed_at, state_reason
        FROM issues
        WHERE closed_at IS NOT NULL
        ORDER BY RANDOM()
        LIMIT %s;
    """, (limit,))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    print(f"[db] {len(rows)} issues rejouées depuis PostgreSQL | 1 issue toutes les {delay}s")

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
    parser.add_argument("--mode", choices=["live", "backfill", "db"], default="live")
    parser.add_argument("--limit", type=int, default=100, help="Nb d'issues (backfill / db)")
    parser.add_argument("--delay", type=float, default=1.0, help="Secondes entre 2 issues (db)")
    args = parser.parse_args()

    kafka_producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP})

    try:
        if(args.mode == "live"):
            stream_live(kafka_producer)
        elif(args.mode == "backfill"):
            stream_backfill(kafka_producer, args.limit)
        else:
            stream_from_db(kafka_producer, args.limit, args.delay)
    except KeyboardInterrupt:
        print("\nArrêt demandé par l'utilisateur.")
    finally:
        kafka_producer.flush()
