## Étape C — Streaming (Kafka)

Un flux d'issues GitHub passe par **Apache Kafka** (mode KRaft, sans Zookeeper). Le consumer nettoie le texte, calcule l'embedding et écrit le tout dans PostgreSQL (Azure) : chaque issue est prête pour l'entraînement dès son arrivée.

```
GitHub API (ou table issues) ──► producer.py ──► topic github.issues.raw ──► consumer.py ──► Azure PostgreSQL
                                                                            nettoyage          table issues
                                                                            + embedding        (+ title_body_embedding)
```

### Ce que font les scripts

- `src/streaming/producer.py` : envoie des issues dans Kafka (même requête GitHub que `collect_issues.py`).
  - `--mode live` : interroge GitHub toutes les 60 s et publie les issues nouvellement fermées.
  - `--mode db` : rejoue des issues déjà présentes en base (démo reproductible, sans appel GitHub).
- `src/streaming/consumer.py` : pour chaque issue reçue, il nettoie le texte, calcule l'embedding (384-d) et écrit l'issue dans `issues`. Si l'issue existe déjà, il complète seulement l'embedding manquant.
- `src/features/text.py` : nettoyage et embedding, partagés par le consumer, `embeddings.py` et la future API (même texte à l'entraînement et en production).
- `src/features/embeddings.py` : rattrapage ponctuel des issues sans embedding.
- `src/models/train.py` : lit directement la table `issues` (plus de Parquet).

### Prérequis

- Docker, et le modèle d'embedding `all-MiniLM-L6-v2` déjà téléchargé (le consumer tourne en mode hors-ligne Hugging Face : sur une machine neuve, lance une fois `python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"`).
- La table `issues` (voir `init.sql`) créée sur Azure, avec l'extension `vector`.
- L'IP de ta machine autorisée dans le pare-feu d'Azure PostgreSQL.
- Aucun proxy actif dans le terminal du consumer (il bloque la connexion à Azure).

```bash
pip install confluent-kafka
```

Fichier `.env` :

```
GITHUB_TOKEN=...
DB_NAME=...
DB_USER=...
DB_PASSWORD=...
DB_HOST=<serveur>.postgres.database.azure.com
DB_PORT=5432
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
KAFKA_TOPIC_ISSUES=github.issues.raw
KAFKA_CONSUMER_GROUP=issue-ingestion
```

`DB_SSLMODE` vaut `require` par défaut ; mets `disable` pour utiliser le PostgreSQL local de Docker.

### Lancement (depuis la racine du projet)

```bash
# 1. Démarrer Kafka (+ interface web optionnelle : http://localhost:8080)
docker compose up -d kafka kafka-ui

# 2. Créer le topic
docker exec kafka /opt/kafka/bin/kafka-topics.sh --create --topic github.issues.raw --bootstrap-server localhost:9092 --partitions 3 --replication-factor 1

# 3. Terminal 1 : consumer
python -m src.streaming.consumer

# 4. Terminal 2 : producer (un des deux)
python -m src.streaming.producer --mode live
python -m src.streaming.producer --mode db --limit 50 --delay 1
```

### Vérification

```bash
# Retard (lag) du consumer
docker exec kafka /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server localhost:9092 --describe --group issue-ingestion
```

```sql
-- Dernières issues, avec la présence de l'embedding
SELECT issue_id, repo_name, closed_at, title_body_embedding IS NOT NULL AS has_embedding
FROM issues ORDER BY created_at DESC LIMIT 5;

-- Issues restant sans embedding (doit tendre vers 0)
SELECT COUNT(*) FROM issues WHERE title_body_embedding IS NULL;
```

### Entraîner avec les nouvelles issues

Aucune étape intermédiaire : `train.py` lit la base.

```bash
python -m src.features.embeddings   # seulement s'il reste des issues sans embedding
python -m src.models.train
```

### Arrêt

`Ctrl+C` dans chaque terminal, puis `docker compose down` pour arrêter Kafka.