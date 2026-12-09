"""
Features texte partagées (src/features/text.py).

Une seule définition du nettoyage et de l'embedding, importée par le consumer Kafka,
le script de rattrapage embeddings.py et (plus tard) l'API FastAPI : le texte vu par
le modèle en production est ainsi toujours identique à celui de l'entraînement.
"""
import re


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


#
# Nettoie le texte d'une issue (même logique que l'ancien cleaning.py).
#
def clean_text(text):
    if(not text):
        return ""

    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)  # Blocs de code triple backticks.
    text = re.sub(r'`.*?`', '', text)                        # Code inline.
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)              # Images Markdown.
    text = re.sub(r'http\S+', '', text)                      # URLs.
    text = re.sub(r'<.*?>', '', text)                        # Balises HTML.
    text = re.sub(r'@\w+', '', text)                         # Mentions.
    text = re.sub(r'\s+', ' ', text).strip()                 # Espaces multiples.

    return text


#
# Texte complet vectorisé : titre + corps nettoyé (corps BRUT en entrée).
#
def build_full_text(title, raw_body):
    return f"{title} {clean_text(raw_body)}".strip()


#
# Charge le modèle d'embedding (import différé : les scripts sans NLP restent légers).
#
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


#
# Embeddings normalisés (384-d), un par texte.
#
def embed(model, texts, batch_size=64):
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True)


#
# Format texte attendu par pgvector pour un embedding.
#
def to_pgvector(embedding):
    return "[" + ",".join(f"{float(v):.8f}" for v in embedding) + "]"