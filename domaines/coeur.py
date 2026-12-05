"""Cardiologie — KNN optimisé par plan Taguchi (notebook heart_disease_knn_taguchi)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

import core
from core import Result, level_from_prob
from .base import Domain, Question

NUM = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "Cholesterol_manquant"]
CAT = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]


def _load():
    df = pd.read_csv(core.DATA / "heart.csv")
    X = df[["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"] + CAT].copy()
    X["Cholesterol_manquant"] = (X["Cholesterol"] == 0).astype(int)
    X["Cholesterol"] = X["Cholesterol"].replace(0, np.nan)
    X["RestingBP"] = X["RestingBP"].replace(0, np.nan)
    X["FastingBS"] = X["FastingBS"].astype(str)
    return X[NUM + CAT], df["HeartDisease"].astype(int), df


def _pre():
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ]
    )


def _to_frame(rows: list[dict]) -> pd.DataFrame:
    """Espace « réponses » (g/L, oui/non) -> espace du jeu de données."""
    recs = []
    for r in rows:
        recs.append(
            {
                "Age": r["Age"],
                "RestingBP": r["RestingBP"],
                "Cholesterol": r["Cholesterol"] * 100.0,  # g/L -> mg/dL
                "MaxHR": r["MaxHR"],
                "Oldpeak": r["Oldpeak"],
                "Cholesterol_manquant": 0,
                "Sex": r["Sex"],
                "ChestPainType": r["ChestPainType"],
                "FastingBS": "1" if r["FastingBS"] == "oui" else "0",
                "RestingECG": r["RestingECG"],
                "ExerciseAngina": "Y" if r["ExerciseAngina"] == "oui" else "N",
                "ST_Slope": r["ST_Slope"],
            }
        )
    return pd.DataFrame.from_records(recs)[NUM + CAT]


def scorer(model, rows):
    return model.predict_proba(_to_frame(rows))[:, 1]


def train():
    X, y, _ = _load()
    snr = lambda a: -10 * np.log10(np.mean(1.0 / np.square(a)))

    def split_encode(p, seed=42):
        Xa, Xr, ya, yr = train_test_split(X, y, train_size=p, stratify=y, random_state=seed)
        Xv, Xt, yv, yt = train_test_split(Xr, yr, test_size=0.5, stratify=yr, random_state=seed)
        pre = _pre()
        return pre, pre.fit_transform(Xa), pre.transform(Xv), ya, yv, Xt, yt, Xa

    PARTS, KS, SEEDS = [0.50, 0.60, 0.70, 0.80], list(range(3, 24, 2)), [0, 1, 2, 3, 4]
    rows = []
    for p in PARTS:
        spl = {s: split_encode(p, s) for s in SEEDS}
        for k in KS:
            tr, va = [], []
            for s in SEEDS:
                _, A, V, ya, yv, *_ = spl[s]
                m = KNeighborsClassifier(k).fit(A, ya)
                tr.append(m.score(A, ya))
                va.append(m.score(V, yv))
            rows.append(
                {
                    "partition": f"{round(p*100)}/{round((1-p)*50)}/{round((1-p)*50)}",
                    "k": k,
                    "train_acc": float(np.mean(tr)),
                    "val_acc": float(np.mean(va)),
                    "snr": float(snr(np.array(va))),
                }
            )
    tag = pd.DataFrame(rows)
    best = tag.loc[tag["snr"].idxmax()]
    best_p, best_k = int(best["partition"].split("/")[0]) / 100, int(best["k"])

    _, _, _, ya, yv, Xt, yt, Xa = split_encode(best_p)
    pipe = Pipeline([("pre", _pre()), ("clf", KNeighborsClassifier(best_k))]).fit(Xa, ya)
    pred, proba = pipe.predict(Xt), pipe.predict_proba(Xt)[:, 1]
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    skf = StratifiedKFold(10, shuffle=True, random_state=42)
    compare = {}
    for name, clf in {f"KNN (k={best_k})": KNeighborsClassifier(best_k), "SVM (RBF)": SVC(probability=True, random_state=42), "Naive Bayes": GaussianNB()}.items():
        full = Pipeline([("pre", _pre()), ("clf", clone(clf))])
        cv = cross_val_score(full, X, y, cv=skf, scoring="accuracy")
        compare[name] = {"cv_mean": float(cv.mean()), "cv_std": float(cv.std())}

    imp = core.permutation_importance_table(lambda d: pipe.predict_proba(d)[:, 1], Xt.copy(), yt.values, NUM[:-1] + CAT)
    names = {"Age": "Âge", "RestingBP": "Tension", "Cholesterol": "Cholestérol", "MaxHR": "FC max", "Oldpeak": "Sous-décalage ST", "Sex": "Sexe", "ChestPainType": "Type de douleur", "FastingBS": "Glycémie à jeun", "RestingECG": "ECG repos", "ExerciseAngina": "Angor d'effort", "ST_Slope": "Pente ST"}
    for it in imp["items"]:
        it["label"] = names.get(it["feature"], it["feature"])

    med = X[["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]].median()
    mode = lambda c: X[c].mode()[0]
    baseline = {
        "Age": float(med["Age"]), "Sex": mode("Sex"), "ChestPainType": mode("ChestPainType"),
        "RestingBP": float(med["RestingBP"]), "Cholesterol": float(med["Cholesterol"]) / 100.0,
        "FastingBS": "non", "RestingECG": mode("RestingECG"), "MaxHR": float(med["MaxHR"]),
        "ExerciseAngina": "non", "Oldpeak": float(med["Oldpeak"]), "ST_Slope": mode("ST_Slope"),
    }
    meta = {
        "baseline": baseline,
        "metrics": {
            "n": int(len(X)), "partition": str(best["partition"]), "k": best_k,
            "accuracy": float(accuracy_score(yt, pred)), "sensibilite": float(tp / (tp + fn)),
            "specificite": float(tn / (tn + fp)), "f1": float(f1_score(yt, pred)),
            "auc": float(roc_auc_score(yt, proba)), "n_test": int(len(yt)),
        },
        "comparaison": compare,
        "taguchi": rows,
        "importance": imp,
        "prevalence": float(y.mean()),
    }
    return pipe, meta


QUESTIONS = [
    Question("_alerte", "Avant tout : ressentez-vous **en ce moment** une douleur thoracique intense ou oppressante, un essoufflement important, ou un malaise ?", "yesno", meta=True),
    Question("Age", "Quel âge avez-vous ?", "number", short="Âge", unit="ans", min=18, max=100, default=50),
    Question("Sex", "Vous êtes…", "choice", short="Sexe", options=[("F", "Une femme"), ("M", "Un homme")]),
    Question("ChestPainType", "Quel type de douleur à la poitrine décririez-vous ?", "choice", short="Type de douleur",
             options=[("TA", "Serrement typique, à l'effort, qui cède au repos"), ("ATA", "Douleur atypique"), ("NAP", "Douleur sans lien avec le cœur"), ("ASY", "Aucune douleur")]),
    Question("ExerciseAngina", "Une douleur thoracique apparaît-elle quand vous faites un effort ?", "yesno", short="Douleur à l'effort"),
    Question("RestingBP", "Quelle est votre tension artérielle systolique au repos (le chiffre le plus haut) ?", "number", short="Tension systolique", unit="mmHg", min=70, max=220, default=125, skippable=True,
             hint="13/8 signifie 130 mmHg."),
    Question("Cholesterol", "Quel est votre taux de cholestérol total ?", "number", short="Cholestérol total", unit="g/L", min=0.8, max=6.0, default=2.0, step=0.05, decimals=2, skippable=True,
             hint="Sur votre bilan sanguin (ex. 2,00 g/L)."),
    Question("FastingBS", "Votre glycémie à jeun dépasse-t-elle 1,20 g/L ?", "yesno", short="Glycémie à jeun élevée", skippable=True),
    Question("_has_ecg", "Disposez-vous d'un compte rendu d'ECG ou d'épreuve d'effort ?", "yesno", meta=True),
    Question("RestingECG", "Que dit l'ECG de repos ?", "choice", short="ECG de repos", skippable=True,
             options=[("Normal", "Normal"), ("ST", "Anomalie de l'onde ST-T"), ("LVH", "Hypertrophie du ventricule gauche")], show_if=lambda a: a.get("_has_ecg") == "oui"),
    Question("MaxHR", "Quelle fréquence cardiaque maximale avez-vous atteinte à l'effort ?", "number", short="FC maximale", unit="bpm", min=60, max=220, default=140, skippable=True, show_if=lambda a: a.get("_has_ecg") == "oui"),
    Question("Oldpeak", "Quel est le sous-décalage du segment ST à l'effort (« oldpeak ») ?", "number", short="Sous-décalage ST", unit="mm", min=-3.0, max=7.0, default=0.0, step=0.1, decimals=1, skippable=True, show_if=lambda a: a.get("_has_ecg") == "oui"),
    Question("ST_Slope", "Quelle est la pente du segment ST à l'effort ?", "choice", short="Pente du segment ST", skippable=True,
             options=[("Up", "Ascendante"), ("Flat", "Plate"), ("Down", "Descendante")], show_if=lambda a: a.get("_has_ecg") == "oui"),
]


def red_flag(a):
    if a.get("_alerte") == "oui":
        return ("Une douleur thoracique intense, un essoufflement important ou un malaise nécessitent une prise en charge immédiate. "
                "**Appelez le 190 (SAMU) maintenant** et ne prenez pas le volant vous-même.")
    return None


def conclude(dom: Domain, a: dict, flag):
    if flag:
        return Result(dom.slug, "Signes d'alerte cardiaque", "urgent", flag, urgent=True, orientation="Urgences — SAMU 190",
                      advice=["Appelez le 190 sans attendre.", "Restez assis ou allongé, ne faites aucun effort.", "Si quelqu'un est près de vous, demandez-lui de rester avec vous."])
    p = dom.score(a)
    lvl = level_from_prob(p)
    expl = dom.explain(a)
    head = {"faible": "Risque cardiaque faible", "modere": "Risque cardiaque modéré", "eleve": "Risque cardiaque élevé"}[lvl]
    summ = {"faible": "D'après vos réponses, le profil ressemble peu à celui des patients atteints de maladie cardiaque.",
            "modere": "Votre profil présente plusieurs éléments qui méritent d'être discutés avec un médecin.",
            "eleve": "Votre profil ressemble nettement à celui de patients atteints de maladie cardiaque : un avis cardiologique est recommandé."}[lvl]
    adv = {"faible": ["Gardez une activité physique régulière et une alimentation équilibrée.", "Faites contrôler tension et cholestérol régulièrement."],
           "modere": ["Prenez rendez-vous avec votre médecin traitant pour un bilan cardiovasculaire.", "Surveillez votre tension et votre glycémie."],
           "eleve": ["Consultez un cardiologue dans les prochains jours.", "Évitez les efforts intenses avant cet avis médical."]}[lvl]
    adv.append("Si une douleur thoracique intense, un malaise ou un essoufflement brutal apparaît : appelez le 190.")
    return Result(dom.slug, head, lvl, summ, score=p, score_label="Probabilité de maladie cardiaque", explain=expl,
                  whatif=dom.whatif(a, p), advice=adv, orientation="Cardiologie")


DOMAIN = Domain(
    slug="coeur", title="Cardiologie", icon="🫀", color="#FFD1DC", accent="#E87A9C",
    tagline="Le cœur, en toute simplicité",
    intro=["Bonjour, je suis **Pulse** 💗 Je vais vous poser quelques questions sur votre cœur.", "Répondez simplement : vous pouvez toujours choisir « Je ne sais pas »."],
    specialty="Cardiologie", model_name="KNN optimisé (plan Taguchi)", dataset_name="Heart Failure Prediction (918 patients)",
    questions=QUESTIONS, trainer=train, scorer=scorer, conclude=conclude, red_flag=red_flag,
    modifiable=[
        {"key": "RestingBP", "target": 120.0, "label": "Tension artérielle", "only_if": lambda v: v > 130},
        {"key": "Cholesterol", "target": 2.0, "label": "Cholestérol total", "only_if": lambda v: v > 2.0},
        {"key": "FastingBS", "target": "non", "label": "Glycémie à jeun"},
    ],
)
