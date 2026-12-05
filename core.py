"""Briques communes : chemins, artefacts de modèles, résultat de consultation, XAI.

L'explicabilité (XAI) est volontairement indépendante du modèle (« model-agnostic ») :
- valeurs de Shapley par échantillonnage de permutations (explication locale, additive),
- importance globale par permutation (calculée à l'entraînement),
- scénarios « et si ? » (contrefactuels simples sur les facteurs modifiables).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
STORAGE = ROOT / "storage"
ART.mkdir(exist_ok=True)
STORAGE.mkdir(exist_ok=True)

SCHEMA = 3  # à incrémenter si la structure des artefacts change

LEVELS = {
    "faible": {"label": "Faible", "emoji": "🌿", "rank": 0},
    "modere": {"label": "Modéré", "emoji": "🌤️", "rank": 1},
    "eleve": {"label": "Élevé", "emoji": "🔶", "rank": 2},
    "urgent": {"label": "Urgent", "emoji": "🚨", "rank": 3},
}


def level_from_prob(p: float, lo: float = 0.35, hi: float = 0.70) -> str:
    return "faible" if p < lo else ("modere" if p < hi else "eleve")


# --------------------------------------------------------------------------- #
#  Artefacts (modèle + métadonnées), invalidés si les versions de libs changent
# --------------------------------------------------------------------------- #
def _versions() -> dict:
    import sklearn

    v = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    for name in ("xgboost", "lightgbm"):
        try:
            v[name] = __import__(name).__version__
        except Exception:  # pragma: no cover
            pass
    return v


def save_artifact(slug: str, obj, meta: dict) -> None:
    joblib.dump(obj, ART / f"{slug}.joblib", compress=3)
    meta = {**meta, "_versions": _versions(), "_schema": SCHEMA}
    (ART / f"{slug}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def load_artifact(slug: str):
    p, m = ART / f"{slug}.joblib", ART / f"{slug}.json"
    if not (p.exists() and m.exists()):
        return None
    meta = json.loads(m.read_text(encoding="utf-8"))
    if meta.get("_schema") != SCHEMA or meta.get("_versions") != _versions():
        return None
    return joblib.load(p), meta


# --------------------------------------------------------------------------- #
#  Résultat de consultation
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    domain: str
    headline: str
    level: str  # faible | modere | eleve | urgent
    summary: str = ""
    score: float | None = None  # probabilité principale (0..1)
    score_label: str = "Probabilité estimée"
    top: list = field(default_factory=list)  # [(libellé, proba)] — ex. maladies candidates
    explain: dict = field(default_factory=dict)  # {"base":p0,"final":p,"items":[...]}
    whatif: list = field(default_factory=list)  # [{"label","from","to","delta"}]
    advice: list = field(default_factory=list)
    orientation: str = ""
    urgent: bool = False
    demo_data: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=float)

    @staticmethod
    def from_json(s: str) -> "Result":
        return Result(**json.loads(s))


# --------------------------------------------------------------------------- #
#  XAI — Shapley par permutations (additif : base + Σ contributions = final)
# --------------------------------------------------------------------------- #
def shapley_permutations(
    proba_rows: Callable[[list], np.ndarray],
    actual: dict,
    baseline: dict,
    keys: list[str],
    n_perm: int = 48,
    seed: int = 7,
) -> dict:
    """Contribution de chaque réponse à la probabilité, par rapport à un profil « typique ».

    Chaque permutation part du profil de référence et y injecte les réponses du patient une à une ;
    la variation de probabilité à chaque étape est la contribution marginale. La moyenne sur
    plusieurs permutations approche la valeur de Shapley (propriété d'efficacité exacte).
    """
    keys = list(keys)
    if not keys:
        p = float(proba_rows([baseline])[0])
        return {"base": p, "final": p, "items": []}
    rng = np.random.default_rng(seed)
    rows, index = [], []
    for _ in range(n_perm):
        order = rng.permutation(len(keys))
        cur = dict(baseline)
        rows.append(dict(cur))
        index.append((None, len(rows) - 1))
        for j in order:
            cur[keys[j]] = actual[keys[j]]
            rows.append(dict(cur))
            index.append((keys[j], len(rows) - 1))
    p = np.asarray(proba_rows(rows), dtype=float)
    contrib = {k: 0.0 for k in keys}
    per = len(keys) + 1
    for b in range(n_perm):
        seg = p[b * per : (b + 1) * per]
        for step, (k, _) in enumerate(index[b * per + 1 : (b + 1) * per]):
            contrib[k] += seg[step + 1] - seg[step]
    base = float(p[0::per].mean())
    items = [{"key": k, "delta": v / n_perm} for k, v in contrib.items()]
    items.sort(key=lambda d: -abs(d["delta"]))
    final = base + sum(i["delta"] for i in items)
    return {"base": base, "final": float(final), "items": items}


def permutation_importance_table(model_proba: Callable, X, y, feature_names, n_repeats: int = 5, seed: int = 0):
    """Importance globale : baisse moyenne de l'AUC quand on permute une colonne (X : DataFrame)."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model_proba(X))
    out = []
    for f in feature_names:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].values)
            drops.append(base - roc_auc_score(y, model_proba(Xp)))
        out.append({"feature": f, "importance": float(np.mean(drops)), "std": float(np.std(drops))})
    out.sort(key=lambda d: -d["importance"])
    return {"auc_ref": float(base), "items": out}
