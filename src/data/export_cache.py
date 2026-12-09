import sys
from pathlib import Path

# Ajoute le répertoire racine du projet au sys.path pour permettre l'importation des modules src.

ROOT_DIR = Path(__file__).resolve().parents[2]

if(str(ROOT_DIR) not in sys.path):
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from src.models.train import load_data_and_features, CONFIG


# Exporte les features et les cibles dans un fichier compressé .npz pour l'utiliser sur Skinner.
def export_features_cache():
    cache_path = CONFIG["paths"]["features_cache"]

    X, y = load_data_and_features()

    np.savez_compressed(cache_path, X=X, y=y)

    print(f"\nCache local sauvegardé dans : {cache_path}")
    print(f"Dimensions : X={X.shape}, y={y.shape}")


if(__name__ == "__main__"):
    export_features_cache()