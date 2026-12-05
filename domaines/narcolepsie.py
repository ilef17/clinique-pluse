"""Médecine du sommeil — ANN (MLP 64-32-16) pour la narcolepsie (notebook TP_ANN_Narcolepsie).

Deux modes :
 • RÉEL  : si `data/narkolepsi_dataset.csv` existe, le chatbot est construit automatiquement à partir de ses colonnes
           (comme le notebook, qui détecte cible/ID/types tout seul) et le modèle est entraîné dessus.
 • DÉMO  : sinon, un jeu simulé à partir de connaissances cliniques générales (somnolence, cataplexie, hallucinations…)
           permet de faire tourner la plateforme. Il est signalé comme tel dans toute l'interface.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import core
from core import Result, level_from_prob
from .base import Domain, Question

REAL_CSV = core.DATA / "narkolepsi_dataset.csv"
REAL = REAL_CSV.exists()


# --------------------------------------------------------------------------- #
#  Jeu DÉMO (simulé)
# --------------------------------------------------------------------------- #
def _demo_data(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.30).astype(int)
    pos = y == 1
    clip = lambda v, a, b: np.clip(v, a, b)
    yn = lambda p_pos, p_neg: np.where(rng.random(n) < np.where(pos, p_pos, p_neg), "oui", "non")
    cata = np.where(pos, rng.choice(["jamais", "rare", "frequente"], n, p=[0.35, 0.25, 0.40]), rng.choice(["jamais", "rare", "frequente"], n, p=[0.95, 0.045, 0.005]))
    df = pd.DataFrame({
        "age": clip(np.where(pos, rng.normal(29, 13, n), rng.normal(38, 16, n)), 8, 80).round(),
        "sexe": rng.choice(["F", "M"], n),
        "epworth": clip(np.where(pos, rng.normal(15.5, 4.2, n), rng.normal(8.5, 4.5, n)), 0, 24).round(),
        "cataplexie": cata,
        "hallucinations": yn(0.45, 0.10),
        "paralysie_sommeil": yn(0.50, 0.13),
        "attaques_par_jour": clip(np.where(pos, rng.normal(3.2, 1.9, n), rng.normal(0.9, 1.1, n)), 0, 8).round(),
        "siestes_reposantes": yn(0.85, 0.45),
        "sommeil_fragmente": yn(0.65, 0.28),
        "duree_nuit": clip(np.where(pos, rng.normal(7.8, 1.5, n), rng.normal(7.0, 1.4, n)), 3, 12).round(1),
        "latence_min": clip(np.where(pos, rng.normal(6, 4, n), rng.normal(17, 11, n)), 1, 60).round(),
        "automatismes": yn(0.45, 0.10),
        "imc": clip(np.where(pos, rng.normal(28.5, 5.5, n), rng.normal(26, 5, n)), 15, 50).round(1),
        "ronflements": yn(0.30, 0.35),
        "antecedents_familiaux": yn(0.08, 0.02),
    })
    df["cible"] = y
    return df


DEMO_SPECS = [
    # (key, kind, label court, question, options/limits)
    ("age", "number", "Âge", "Quel âge avez-vous ?", dict(unit="ans", min=8, max=90, default=30)),
    ("sexe", "choice", "Sexe", "Vous êtes…", dict(options=[("F", "Une femme"), ("M", "Un homme")])),
    ("epworth", "number", "Score d'Epworth", "Sur l'échelle d'Epworth (somnolence, de 0 à 24), quel est votre score ?", dict(unit="/24", min=0, max=24, default=10, hint="Si vous ne le connaissez pas, estimez : 0–10 normal, 11–24 somnolence excessive.")),
    ("attaques_par_jour", "number", "Attaques de sommeil / jour", "Combien de fois par jour vous endormez-vous de façon irrépressible, même en agissant ou en parlant ?", dict(unit="fois", min=0, max=8, default=1)),
    ("siestes_reposantes", "yesno", "Siestes réparatrices", "Après une courte sieste (10–20 min), vous sentez-vous reposé(e) ?", {}),
    ("cataplexie", "choice", "Cataplexie", "Avez-vous des pertes soudaines de tonus musculaire (genoux qui lâchent, mâchoire qui tombe) déclenchées par une émotion, comme le rire ?",
     dict(options=[("jamais", "Jamais"), ("rare", "Rarement"), ("frequente", "Souvent")])),
    ("hallucinations", "yesno", "Hallucinations à l'endormissement", "À l'endormissement ou au réveil, voyez-vous ou entendez-vous des choses qui n'existent pas ?", {}),
    ("paralysie_sommeil", "yesno", "Paralysie du sommeil", "Vous arrive-t-il de vous réveiller incapable de bouger, tout en étant conscient(e) ?", {}),
    ("automatismes", "yesno", "Gestes automatiques", "Faites-vous parfois des gestes automatiques dont vous ne vous souvenez pas (écrire, ranger…) ?", {}),
    ("sommeil_fragmente", "yesno", "Sommeil nocturne fragmenté", "Vos nuits sont-elles hachées de nombreux réveils ?", {}),
    ("duree_nuit", "number", "Durée de sommeil nocturne", "Combien d'heures dormez-vous en moyenne la nuit ?", dict(unit="h", min=3, max=12, default=7, step=0.5, decimals=1)),
    ("latence_min", "number", "Délai d'endormissement", "En combien de minutes vous endormez-vous, une fois couché(e) ?", dict(unit="min", min=1, max=60, default=15, skippable=True)),
    ("imc", "number", "IMC", "Quel est votre indice de masse corporelle (IMC) ?", dict(unit="kg/m²", min=15, max=50, default=25, step=0.5, decimals=1, skippable=True, hint="IMC = poids (kg) ÷ taille² (m)")),
    ("ronflements", "yesno", "Ronflements", "Ronflez-vous fortement ou vous a-t-on signalé des pauses respiratoires la nuit ?", dict(skippable=True)),
    ("antecedents_familiaux", "yesno", "Antécédents familiaux", "Un membre de votre famille a-t-il une narcolepsie ?", dict(skippable=True)),
]


def _prettify(c: str) -> str:
    return c.replace("_", " ").strip().capitalize()


def _est_positif(v) -> bool:
    v = str(v).strip().lower()
    neg = any(m in v for m in ["tidak", "bukan", "non", "negatif", "negative", "no", "false"])
    pos = any(m in v for m in ["narko", "narco", "ya", "yes", "positif", "positive", "true"]) or v in ("1", "1.0")
    return pos and not neg


def _load_real():
    df = pd.read_csv(REAL_CSV)
    kws = ["diagnos", "narkolep", "narcolep", "label", "target", "kelas", "class"]
    cands = [c for c in df.columns if any(m in c.lower() for m in kws)]
    cible = cands[-1] if cands else df.columns[-1]
    ids = [c for c in df.columns if c != cible and (("id" in c.lower().split("_")) or c.lower() in ("id", "no", "nama", "name")) and df[c].nunique() == len(df)]
    df = df.drop(columns=ids)
    y = df[cible].astype(str).map(_est_positif).astype(int)
    return df.drop(columns=[cible]), y


def _real_specs(X: pd.DataFrame):
    specs = []
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_numeric_dtype(s):
            u = s.dropna().unique()
            if set(np.unique(u)) <= {0, 1}:
                specs.append((c, "choice", _prettify(c), f"« {_prettify(c)} » vous concerne-t-il ?", dict(options=[(0, "Non"), (1, "Oui")], skippable=True)))
            else:
                isint = bool((s.dropna() % 1 == 0).all())
                specs.append((c, "number", _prettify(c), f"Quelle est la valeur de « {_prettify(c)} » ?",
                              dict(unit="", min=float(s.min()), max=float(s.max()), default=float(s.median()), decimals=0 if isint else 1, step=1.0 if isint else 0.1, skippable=True)))
        else:
            opts = sorted(s.dropna().astype(str).unique().tolist())[:12]
            specs.append((c, "choice", _prettify(c), f"Pour « {_prettify(c)} », quelle option vous correspond ?", dict(options=[(o, o) for o in opts], skippable=True)))
    return specs


if REAL:
    _X0, _y0 = _load_real()
    SPECS = _real_specs(_X0)
else:
    SPECS = DEMO_SPECS

FEATS = [s[0] for s in SPECS]
NUMS = [s[0] for s in SPECS if s[1] == "number"]
CATS = [s[0] for s in SPECS if s[1] != "number"]


def _to_frame(rows):
    return pd.DataFrame.from_records([{k: r.get(k) for k in FEATS} for r in rows])[FEATS]


def scorer(model, rows):
    return model.predict_proba(_to_frame(rows))[:, 1]


def _pipe():
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATS),
    ])
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation="relu", solver="adam", alpha=1e-4, learning_rate_init=1e-3, batch_size=32,
                        early_stopping=True, validation_fraction=0.2, n_iter_no_change=20, max_iter=300, random_state=42)
    return Pipeline([("pre", pre), ("mlp", mlp)])


def _balance(X, y, seed=42):
    """Sur-échantillonne la classe minoritaire (équivalent du class_weight='balanced' du notebook Keras)."""
    idx1, idx0 = np.where(y.values == 1)[0], np.where(y.values == 0)[0]
    minor, major = (idx1, idx0) if len(idx1) < len(idx0) else (idx0, idx1)
    extra = np.random.default_rng(seed).choice(minor, size=len(major) - len(minor), replace=True)
    keep = np.concatenate([major, minor, extra])
    return X.iloc[keep], y.iloc[keep]


def train():
    if REAL:
        X, y = _load_real()
    else:
        d = _demo_data()
        X, y = d[FEATS], d["cible"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    Xb, yb = _balance(Xtr, ytr)
    pipe = _pipe().fit(Xb, yb)
    proba = pipe.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    lr = Pipeline([("pre", _pipe().named_steps["pre"]), ("lr", LogisticRegression(max_iter=2000, class_weight="balanced"))]).fit(Xtr, ytr)
    imp = core.permutation_importance_table(lambda d: pipe.predict_proba(d)[:, 1], Xte.copy(), yte.values, FEATS)
    lab = {s[0]: s[2] for s in SPECS}
    for it in imp["items"]:
        it["label"] = lab.get(it["feature"], it["feature"])
    baseline = {}
    for s in SPECS:
        c = s[0]
        if s[1] == "number":
            baseline[c] = float(X[c].median())
        else:
            m = X[c].dropna().mode()
            baseline[c] = m[0] if len(m) else s[4].get("options", [("non", "")])[0][0]
    if not REAL:
        baseline.update({"cataplexie": "jamais", "hallucinations": "non", "paralysie_sommeil": "non", "automatismes": "non", "sommeil_fragmente": "non"})
    meta = {
        "baseline": baseline,
        "mode": "reel" if REAL else "demo",
        "metrics": {"n": int(len(X)), "n_test": int(len(yte)), "prevalence": float(y.mean()), "accuracy": float(accuracy_score(yte, pred)), "precision": float(precision_score(yte, pred)),
                    "sensibilite": float(recall_score(yte, pred)), "f1": float(f1_score(yte, pred)), "auc": float(roc_auc_score(yte, proba)),
                    "auc_regression_logistique": float(roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])), "architecture": "MLP 64-32-16 · ReLU · Adam · L2 1e-4 · arrêt précoce"},
        "importance": imp,
        "prevalence": float(y.mean()),
        "caveat": ("MODE DÉMO : ce modèle est entraîné sur des données SIMULÉES à partir de connaissances cliniques générales. Ses performances ne prouvent rien. "
                   "Déposez `narkolepsi_dataset.csv` dans `data/` puis `python train_all.py` pour l'entraîner sur vos vraies données.") if not REAL else "",
    }
    return pipe, meta


def _questions():
    qs = [Question("_somnolence", "Avant de commencer : vous sentez-vous **là, maintenant**, trop somnolent(e) pour conduire ou utiliser une machine ?", "yesno", meta=True)]
    for key, kind, short, text, o in SPECS:
        qs.append(Question(key, text, kind, short=short, options=o.get("options", []), unit=o.get("unit", ""), min=o.get("min"), max=o.get("max"), step=o.get("step"),
                           default=o.get("default"), decimals=o.get("decimals", 0), hint=o.get("hint", ""), skippable=o.get("skippable", False) or REAL))
    return qs


def conclude(dom: Domain, a: dict, flag):
    p = dom.score(a)
    lvl = level_from_prob(p)
    expl = dom.explain(a)
    head = {"faible": "Narcolepsie peu probable", "modere": "Narcolepsie possible", "eleve": "Narcolepsie probable"}[lvl]
    summ = {"faible": "Vos réponses ressemblent peu au tableau clinique de la narcolepsie. Une somnolence persistante mérite quand même un avis si elle vous gêne.",
            "modere": "Certains signes évoquent un trouble du sommeil. Un avis spécialisé permettrait d'y voir clair (la narcolepsie n'est qu'une des causes possibles).",
            "eleve": "Votre profil évoque nettement une narcolepsie. Seul un examen en centre du sommeil (polysomnographie + tests de latence d'endormissement) peut confirmer."}[lvl]
    adv = {"faible": ["Gardez des horaires de sommeil réguliers.", "Si la somnolence persiste, parlez-en à votre médecin (apnées, manque de sommeil, thyroïde…)."],
           "modere": ["Tenez un agenda du sommeil pendant 2 semaines.", "Consultez votre médecin traitant, qui pourra vous orienter vers un centre du sommeil."],
           "eleve": ["Prenez rendez-vous avec un neurologue ou un centre du sommeil.", "Tenez un agenda du sommeil et notez les épisodes de cataplexie.", "Évitez de conduire en cas de somnolence."]}[lvl]
    if a.get("_somnolence") == "oui":
        adv.insert(0, "⚠️ Ne conduisez pas et n'utilisez pas de machine tant que vous êtes somnolent(e).")
    return Result(dom.slug, head, lvl, summ, score=p, score_label="Probabilité de narcolepsie", explain=expl, whatif=[], advice=adv, orientation="Neurologie — centre du sommeil")


DOMAIN = Domain(
    slug="narcolepsie", title="Sommeil", icon="😴", color="#C9F0E3", accent="#4FB59A",
    tagline="Somnolence : comprendre pourquoi",
    intro=["Bonjour, je suis **Pulse** 💗 Je vais vous interroger sur votre sommeil et votre somnolence dans la journée.", "Pensez à vos dernières semaines pour répondre."],
    specialty="Neurologie — médecine du sommeil", model_name="Réseau de neurones (MLP 64-32-16)",
    dataset_name=("Comprehensive Dataset for Narcolepsy Detection (Kaggle)" if REAL else "Données simulées (démonstration)"),
    questions=_questions(), trainer=train, scorer=scorer, conclude=conclude, demo=not REAL,
    artifact_key="narcolepsie_reel" if REAL else "narcolepsie_demo",
)
