## Étape C — Streaming (Kafka)

Ingestion d'un flux continu d'issues GitHub via **Apache Kafka** (mode KRaft, sans Zookeeper) et scoring à la volée.

### Architecture

```
GitHub API ──► producer.py ──► [topic github.issues.raw] ──► consumer.py ──┬─► Azure PostgreSQL : issues + predictions_log
 (ou table issues                                             (nettoyage +  │
  d'Azure en mode db)                                          LightGBM)    └─► [topic github.issues.predictions]
```

- `src/streaming/producer.py` : même requête que `collect_issues.py`, mais publie dans Kafka au lieu d'écrire en base. Modes : `live` (flux continu des issues nouvellement fermées), `backfill` (parcours identique à `collect_issues.py`), `db` (rejeu d'issues déjà stockées dans Azure).
- `src/streaming/consumer.py` : insère l'issue dans la table `issues` (Azure), applique le même nettoyage qu'à l'entraînement, prédit le temps de résolution, enregistre dans `predictions_log` (avec le temps réel) et republie le résultat.

### Prérequis

```bash
pip install confluent-kafka
```

Ajouter au `.env` :

```
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
KAFKA_TOPIC_ISSUES=github.issues.raw
KAFKA_TOPIC_PREDICTIONS=github.issues.predictions
KAFKA_CONSUMER_GROUP=issue-scoring
```

### Lancement

1. Démarrer Kafka (et l'interface web, optionnelle sur http://localhost:8080) :

```bash
docker compose up -d kafka kafka-ui
```

2. Créer les topics :

```bash
docker exec kafka /opt/kafka/bin/kafka-topics.sh --create --topic github.issues.raw --bootstrap-server localhost:9092 --partitions 3 --replication-factor 1
docker exec kafka /opt/kafka/bin/kafka-topics.sh --create --topic github.issues.predictions --bootstrap-server localhost:9092 --partitions 3 --replication-factor 1
```

3. Lancer le consumer (terminal 1, depuis la racine du projet) :

```bash
python -m src.streaming.consumer
```

4. Lancer le producer (terminal 2) :

```bash
# Flux continu : interroge GitHub toutes les 60 s (issues nouvellement fermées)
python -m src.streaming.producer --mode live

# Démo reproductible : rejoue 50 issues de la base Azure, une par seconde
python -m src.streaming.producer --mode db --limit 50 --delay 1

# Parcours identique à collect_issues.py
python -m src.streaming.producer --mode backfill --limit 200
```

### Vérification

```bash
# Prédictions publiées dans Kafka
docker exec kafka /opt/kafka/bin/kafka-console-consumer.sh --topic github.issues.predictions --bootstrap-server localhost:9092 --from-beginning

# Prédictions enregistrées en base Azure (psql ou client SQL de ton choix)
SELECT issue_id, repo_name, predicted_hours, actual_hours, predicted_at FROM predictions_log ORDER BY id DESC LIMIT 5;

# Retard (lag) du consumer
docker exec kafka /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server localhost:9092 --describe --group issue-scoring
```
