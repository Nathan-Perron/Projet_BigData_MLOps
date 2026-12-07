import os
import yaml
import psycopg2
import polars as pl
from dotenv import load_dotenv
from psycopg2.extras import execute_batch
from sentence_transformers import SentenceTransformer


# Charge les variables d'environnement depuis le fichier .env.
load_dotenv()

# Définie le chemin vers le fichier de configuration YAML.
CONFIG_PATH = "config/config.yaml"

# Charge la configuration depuis le fichier config.yaml.
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

# Configuration des paramètres pour la génération d'embeddings.
MODEL_NAME = CONFIG["nlp"]["model_name"]
PARQUET_PATH = CONFIG["paths"]["cleaned_data"]

# 
# Fonction pour générer et stocker les embeddings des issues.
#
def generate_and_store_embeddings():

    # Vérifie si le fichier Parquet existe avant de continuer.
    if(not os.path.exists(PARQUET_PATH)):
        raise FileNotFoundError(f"Le fichier {PARQUET_PATH} n'existe pas.")

    print(f"Chargement des données nettoyées depuis : {PARQUET_PATH}...")

    df = pl.read_parquet(PARQUET_PATH)

    # Prépare les données pour la génération d'embeddings.
    issue_ids = df["issue_id"].to_list()
    full_texts = df["full_text"].to_list()

    print(f"\nNombre d'issues à vectoriser : {len(full_texts)}")

    print(f"\nChargement du modèle NLP ({MODEL_NAME})...")

    # Charge le modèle de génération d'embeddings.
    model = SentenceTransformer(MODEL_NAME)

    print(f"\nCalcul des embeddings sémantiques ({CONFIG['nlp']['embedding_dim']}-d)...")   

    # Calcule les embeddings pour le texte complet des issues.
    embeddings = model.encode(
        full_texts,
        batch_size=CONFIG["nlp"]["batch_size"],
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print("\nMise à jour des vecteurs dans PostgreSQL (pgvector)...")

    conn = psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        sslmode="require"
    )
    cursor = conn.cursor()

    # Requête SQL pour mettre à jour les embeddings dans la base de données.
    update_query = """
    UPDATE issues
    SET title_body_embedding = %s::vector
    WHERE issue_id = %s;
    """

    # Formate les données pour l'insertion.
    updates = [(embedding.tolist(), int(issue_id)) for issue_id, embedding in zip(issue_ids, embeddings)]

    # Insert les embeddings dans la base de données.
    execute_batch(cursor, update_query, updates, page_size=500)
    conn.commit()

    print(f"\nSuccès ! {len(updates)} vecteurs insérés dans 'title_body_embedding'.")

    cursor.close()
    conn.close()


if(__name__ == "__main__"):
    generate_and_store_embeddings()