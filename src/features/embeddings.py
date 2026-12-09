"""
Rattrapage : calcule les embeddings des issues de la table `issues` qui n'en ont pas
(collecte batch initiale, ou changement de modèle d'embedding après remise à NULL).
Le consumer Kafka s'en charge déjà pour les nouvelles issues.

Lancement (depuis la racine) :
  python -m src.features.embeddings
"""
import os
import psycopg2
from dotenv import load_dotenv

from src.features.text import build_full_text, load_embedder, embed, to_pgvector


load_dotenv()

BATCH_SIZE = 500


def fill_missing_embeddings():
    conn = psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        sslmode=os.getenv("DB_SSLMODE", "require")
    )

    with conn.cursor() as cursor:
        cursor.execute("SELECT issue_id, title, body_clean FROM issues WHERE title_body_embedding IS NULL;")
        rows = cursor.fetchall()

    print(f"Issues sans embedding : {len(rows)}")

    if(not rows):
        conn.close()
        return

    model = load_embedder()

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        texts = [build_full_text(title, body) for _, title, body in batch]
        embeddings = embed(model, texts)

        with conn.cursor() as cursor:
            cursor.executemany(
                "UPDATE issues SET title_body_embedding = %s::vector WHERE issue_id = %s;",
                [(to_pgvector(e), issue_id) for (issue_id, _, _), e in zip(batch, embeddings)]
            )
        conn.commit()
        print(f"  -> {min(start + BATCH_SIZE, len(rows))}/{len(rows)}")

    conn.close()
    print("Terminé.")


if(__name__ == "__main__"):
    fill_missing_embeddings()