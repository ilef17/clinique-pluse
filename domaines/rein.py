"""Néphrologie — ANN (15 neurones, sigmoïde) sur le jeu CKD (notebook notebook_ckd_ann)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import core
from core import Result, level_from_prob
from .base import Domain, Question

NUM = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]
CAT = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
YES = {"htn", "dm", "cad", "pe", "ane"}  # variables oui/non du jeu de données ("yes"/"no")
LABELS = {
    "age": "Âge", "bp": "Tension diastolique", "sg": "Densité urinaire", "al": "Albumine urinaire", "su": "Sucre urinaire",
    "bgr": "Glycémie", "bu": "Urée sanguine", "sc": "Créatinine", "sod": "Sodium", "pot": "Potassium",
    "hemo": "Hémoglobine", "pcv": "Hématocrite", "wbcc": "Globules blancs", "rbcc": "Globules rouges",
    "rbc": "Hématies urinaires", "pc": "Cellules de pus", "pcc": "Amas de pus", "ba": "Bactéries",
    "htn": "Hypertension", "dm": "Diabète", "cad": "Maladie coronarienne", "appet": "Appétit", "pe": "Œdème des pieds", "ane": "Anémie",
}


def _load():
    df = pd.read_csv(core.DATA / "ckd.csv", na_values=["?", "\t?"], skipinitialspace=True)
    for c in CAT + ["class"]:
        df[c] = df[c].astype("object").where(df[c].notna(), np.nan)
        df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    y = (df["class"] == "ckd").astype(int)
    return df[NUM + CAT], y


def _to_frame(rows):
    recs = []
    for r in rows:
        d = {k: r[k] for k in NUM}
        for c in CAT:
            v = r[c]
            d[c] = ("yes" if v == "oui" else "no") if c in YES else v
        recs.append(d)
    return pd.DataFrame.from_records(recs)[NUM + CAT]


def scorer(model, rows):
    return model.predict_proba(_to_frame(rows))[:, 1]


def _prep():
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
        ]
    )


def _ann():
    return MLPClassifier(hidden_layer_sizes=(15,), activation="logistic", solver="adam", alpha=1e-2, max_iter=2000, random_state=42)


def train():
    X, y = _load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = Pipeline([("prep", _prep()), ("model", _ann())])
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="accuracy")
    pipe.fit(Xtr, ytr)
    pred, proba = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
    imp = core.permutation_importance_table(lambda d: pipe.predict_proba(d)[:, 1], Xte.copy(), yte.values, NUM + CAT)
    for it in imp["items"]:
        it["label"] = LABELS.get(it["feature"], it["feature"])
    # modèle final : réentraîné sur tous les patients pour l'usage
    final = Pipeline([("prep", _prep()), ("model", _ann())]).fit(X, y)

    def mode(c):
        m = X[c].mode()
        return m[0] if len(m) else "normal"

    baseline = {c: float(X[c].median()) for c in NUM}
    baseline.update({c: ("non" if c in YES else mode(c)) for c in CAT})
    baseline["appet"] = "good"
    meta = {
        "baseline": baseline,
        "metrics": {
            "n": int(len(X)), "n_test": int(len(yte)), "accuracy": float(accuracy_score(yte, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(yte, pred)), "f1_macro": float(f1_score(yte, pred, average="macro")),
            "sensibilite": float(recall_score(yte, pred)), "specificite": float(recall_score(yte, pred, pos_label=0)),
            "auc": float(roc_auc_score(yte, proba)), "cv_accuracy": float(cv_acc.mean()), "cv_std": float(cv_acc.std()),
            "architecture": "1 couche cachée · 15 neurones · sigmoïde · Adam · α=1e-2",
        },
        "importance": imp,
        "prevalence": float(y.mean()),
    }
    return final, meta


has_labs = lambda a: a.get("_bilan") == "oui"
G = "bilan"
QUESTIONS = [
    Question("age", "Quel âge avez-vous ?", "number", short="Âge", unit="ans", min=2, max=95, default=50),
    Question("htn", "Un médecin vous a-t-il déjà dit que vous aviez de l'hypertension artérielle ?", "yesno", short="Hypertension"),
    Question("dm", "Êtes-vous diabétique ?", "yesno", short="Diabète"),
    Question("cad", "Avez-vous une maladie des artères du cœur (coronaropathie) ?", "yesno", short="Maladie coronarienne"),
    Question("appet", "Comment est votre appétit ces derniers temps ?", "choice", short="Appétit", options=[("good", "Normal"), ("poor", "Diminué")]),
    Question("pe", "Avez-vous les pieds ou les chevilles gonflés (œdèmes) ?", "yesno", short="Œdème des pieds"),
    Question("ane", "Vous a-t-on déjà dit que vous étiez anémique ?", "yesno", short="Anémie"),
    Question("bp", "Quelle est votre tension diastolique (le chiffre le plus bas) ?", "number", short="Tension diastolique", unit="mmHg", min=40, max=140, default=80, skippable=True, hint="13/8 signifie 80 mmHg."),
    Question("_bilan", "Avez-vous sous la main un bilan sanguin ou urinaire récent ?", "yesno", meta=True),
    Question("sc", "Créatinine sanguine ?", "number", short="Créatinine", unit="mg/dL", min=0.3, max=20, default=1.0, step=0.1, decimals=1, skippable=True, group=G, show_if=has_labs, hint="Si votre labo donne des µmol/L, divisez par 88,4."),
    Question("hemo", "Hémoglobine ?", "number", short="Hémoglobine", unit="g/dL", min=3, max=18, default=13.0, step=0.1, decimals=1, skippable=True, group=G, show_if=has_labs),
    Question("bu", "Urée sanguine ?", "number", short="Urée sanguine", unit="mg/dL", min=5, max=300, default=35, skippable=True, group=G, show_if=has_labs, hint="Si le labo donne des g/L, multipliez par 100."),
    Question("al", "Albumine dans les urines (échelle 0 à 5 sur la bandelette) ?", "number", short="Albumine urinaire", unit="/5", min=0, max=5, default=0, skippable=True, group=G, show_if=has_labs),
    Question("sg", "Densité urinaire ?", "choice", short="Densité urinaire", skippable=True, group=G, show_if=has_labs,
             options=[(1.005, "1,005"), (1.010, "1,010"), (1.015, "1,015"), (1.020, "1,020"), (1.025, "1,025")]),
    Question("su", "Sucre dans les urines (échelle 0 à 5) ?", "number", short="Sucre urinaire", unit="/5", min=0, max=5, default=0, skippable=True, group=G, show_if=has_labs),
    Question("bgr", "Glycémie ?", "number", short="Glycémie", unit="mg/dL", min=40, max=500, default=110, skippable=True, group=G, show_if=has_labs, hint="Si le labo donne des g/L, multipliez par 100."),
    Question("pcv", "Hématocrite ?", "number", short="Hématocrite", unit="%", min=9, max=60, default=42, skippable=True, group=G, show_if=has_labs),
    Question("rbcc", "Globules rouges ?", "number", short="Globules rouges", unit="M/µL", min=2, max=8, default=4.8, step=0.1, decimals=1, skippable=True, group=G, show_if=has_labs),
    Question("wbcc", "Globules blancs ?", "number", short="Globules blancs", unit="/µL", min=2000, max=26000, default=8000, step=100, skippable=True, group=G, show_if=has_labs),
    Question("sod", "Sodium sanguin ?", "number", short="Sodium", unit="mmol/L", min=100, max=165, default=138, skippable=True, group=G, show_if=has_labs),
    Question("pot", "Potassium sanguin ?", "number", short="Potassium", unit="mmol/L", min=2.0, max=8.0, default=4.4, step=0.1, decimals=1, skippable=True, group=G, show_if=has_labs),
    Question("rbc", "Globules rouges dans les urines ?", "choice", short="Hématies urinaires", skippable=True, group=G, show_if=has_labs, options=[("normal", "Normal"), ("abnormal", "Anormal")]),
    Question("pc", "Cellules de pus dans les urines ?", "choice", short="Cellules de pus", skippable=True, group=G, show_if=has_labs, options=[("normal", "Normal"), ("abnormal", "Anormal")]),
    Question("pcc", "Amas de pus dans les urines ?", "choice", short="Amas de pus", skippable=True, group=G, show_if=has_labs, options=[("notpresent", "Absents"), ("present", "Présents")]),
    Question("ba", "Bactéries dans les urines ?", "choice", short="Bactéries urinaires", skippable=True, group=G, show_if=has_labs, options=[("notpresent", "Absentes"), ("present", "Présentes")]),
]


def conclude(dom: Domain, a: dict, flag):
    p = dom.score(a)
    lvl = level_from_prob(p)
    expl = dom.explain(a)
    n_labs = sum(1 for q in QUESTIONS if q.group == G and a.get(q.key) is not None)
    head = {"faible": "Risque rénal faible", "modere": "Risque rénal modéré", "eleve": "Risque de maladie rénale chronique élevé"}[lvl]
    summ = {"faible": "Vos réponses ressemblent peu à celles de patients atteints de maladie rénale chronique.",
            "modere": "Certains éléments de votre profil sont compatibles avec une atteinte rénale : un bilan de contrôle est conseillé.",
            "eleve": "Votre profil ressemble nettement à celui de patients atteints de maladie rénale chronique : consultez un néphrologue."}[lvl]
    adv = {"faible": ["Buvez suffisamment et limitez l'excès de sel.", "Contrôlez votre tension et votre glycémie une fois par an."],
           "modere": ["Faites doser créatinine, urée et albumine dans les urines.", "Évitez l'automédication avec des anti-inflammatoires (ibuprofène, etc.)."],
           "eleve": ["Prenez rendez-vous avec un néphrologue rapidement.", "Évitez les anti-inflammatoires sans avis médical.", "Apportez tous vos derniers bilans à la consultation."]}[lvl]
    if n_labs < 4:
        # Sans bilan, le modèle n'a presque rien de discriminant : on le dit clairement plutôt que de conclure.
        lvl = "faible" if p < 0.35 else "modere"
        head = "Estimation limitée : bilan manquant"
        summ = ("Sans résultats d'analyses, l'analyse ne peut pas se prononcer de façon fiable. "
                "Un dosage de la créatinine et une bandelette urinaire suffisent généralement pour y voir clair.")
        adv = ["Demandez à votre médecin un bilan rénal simple (créatinine + bandelette urinaire).",
               "C'est d'autant plus utile si vous avez du diabète ou de l'hypertension.", "Évitez les anti-inflammatoires sans avis médical."]
    return Result(dom.slug, head, lvl, summ, score=p, score_label="Probabilité de maladie rénale chronique", explain=expl,
                  whatif=dom.whatif(a, p), advice=adv, orientation="Néphrologie")


DOMAIN = Domain(
    slug="rein", title="Néphrologie", icon="🫘", color="#CDE7FF", accent="#5C9BD6",
    tagline="Vos reins, vos analyses",
    intro=["Bonjour, je suis **Pulse** 💗 Je vais vous poser des questions sur votre santé rénale.", "Si vous avez un bilan d'analyses, ce sera utile — sinon, on s'en passe."],
    specialty="Néphrologie", model_name="Réseau de neurones (ANN 15 neurones)", dataset_name="Chronic Kidney Disease (400 patients)",
    questions=QUESTIONS, trainer=train, scorer=scorer, conclude=conclude,
    modifiable=[{"key": "bp", "target": 80.0, "label": "Tension diastolique", "only_if": lambda v: v > 90}, {"key": "bgr", "target": 110.0, "label": "Glycémie", "only_if": lambda v: v > 140}],
)
