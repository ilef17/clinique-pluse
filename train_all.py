"""Entraîne (ou réentraîne) tous les modèles et écrit artifacts/*.joblib + *.json.

    python train_all.py          # entraîne ce qui manque ou ce qui est périmé
    python train_all.py --force  # réentraîne tout
"""
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import core
from domaines import DOMAINES


def main(force: bool = False):
    for slug, d in DOMAINES.items():
        if force:
            for ext in ("joblib", "json"):
                (core.ART / f"{d.artifact_key}.{ext}").unlink(missing_ok=True)
        t = time.time()
        meta = d.meta
        m = meta["metrics"]
        key = next((k for k in ("accuracy", "auc", "roc_auc", "accuracy_sans_doublons") if k in m), None)
        print(f"✓ {slug:<12} {time.time() - t:5.1f}s  {key}={m.get(key, float('nan')):.3f}" + ("  [DÉMO]" if d.demo else ""))


if __name__ == "__main__":
    main("--force" in sys.argv)
