"""Santé mentale (étudiants) — LightGBM optimisé (notebook Projet_Depression_Etudiants)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import core
from core import Result, level_from_prob
from .base import Domain, Question

SEED = 42
# Meilleurs hyperparamètres trouvés par Optuna dans le notebook (AUC CV = 0,9996)
BEST = dict(n_estimators=510, learning_rate=0.026246034348817344, num_leaves=42, max_depth=9, min_child_samples=10,
            subsample=0.7861992873214305, subsample_freq=1, colsample_bytree=0.7522028028432476,
            reg_alpha=0.0023121412643013193, reg_lambda=0.001054733672186778)
NUM = ["Age", "Current_semester", "CGPA", "Cost_without_study"]
CAT = ["Gender", "Family_background", "Relationship_status", "Marital_status", "Living_style", "friend_circle", "Health_condition", "Home_division"]
COLS = ["Gender", "Age", "Family_background", "Relationship_status", "Marital_status", "Living_style", "Current_semester", "CGPA",
        "friend_circle", "Health_condition", "Cost_without_study", "Home_division"]


def _load():
    d = pd.read_csv(core.DATA / "student_depression.csv", sep=";", decimal=",")  # séparateur « ; » et virgule décimale
    return d[COLS], (d["Depression"] == "Yes").astype(int)


def _prep():
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False))]), CAT),
        ]
    )


def _pipe(clf):
    return Pipeline([("prep", _prep()), ("clf", clf)])


def _lgbm():
    return LGBMClassifier(class_weight="balanced", random_state=SEED, verbose=-1, **BEST)


def _to_frame(rows):
    recs = []
    for r in rows:
        d = dict(r)
        d["CGPA"] = float(r["CGPA"]) / 20.0 * 4.0  # note /20 (système tunisien) -> échelle /4 du jeu de données
        d["friend_circle"] = "Yes" if r["friend_circle"] == "oui" else "No"
        recs.append(d)
    return pd.DataFrame.from_records(recs)[COLS]


def scorer(model, rows):
    return model.predict_proba(_to_frame(rows))[:, 1]


def train():
    X, y = _load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    auc_cv = cross_val_score(_pipe(_lgbm()), Xtr, ytr, cv=cv, scoring="roc_auc")
    m = _pipe(_lgbm()).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    base = _pipe(LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xtr, ytr)
    pb = base.predict_proba(Xte)[:, 1]
    # variante sans « état de santé auto-évalué » : mesure la dépendance du modèle à cette seule variable
    cols_nh = [c for c in COLS if c != "Health_condition"]
    NUM_b, CAT_b = list(NUM), list(CAT)
    CAT[:] = [c for c in CAT if c != "Health_condition"]
    try:
        auc_nh = cross_val_score(_pipe(_lgbm()), Xtr[cols_nh], ytr, cv=cv, scoring="roc_auc").mean()
    finally:
        CAT[:] = CAT_b
    imp = core.permutation_importance_table(lambda d: m.predict_proba(d)[:, 1], Xte.copy(), yte.values, COLS)
    names = {"Gender": "Genre", "Age": "Âge", "Family_background": "Milieu familial", "Relationship_status": "Situation amoureuse", "Marital_status": "Situation matrimoniale",
             "Living_style": "Logement", "Current_semester": "Semestre", "CGPA": "Moyenne", "friend_circle": "Cercle d'amis", "Health_condition": "État de santé", "Cost_without_study": "Dépenses hors études", "Home_division": "Région d'origine"}
    for it in imp["items"]:
        it["label"] = names.get(it["feature"], it["feature"])
    final = _pipe(_lgbm()).fit(X, y)
    mode = lambda c: X[c].mode()[0]
    baseline = {"Gender": mode("Gender"), "Age": float(X["Age"].median()), "Family_background": mode("Family_background"),
                "Relationship_status": mode("Relationship_status"), "Marital_status": mode("Marital_status"), "Living_style": mode("Living_style"),
                "Current_semester": float(X["Current_semester"].median()), "CGPA": float(X["CGPA"].median()) / 4.0 * 20.0, "friend_circle": "oui",
                "Health_condition": "Normal", "Cost_without_study": float(X["Cost_without_study"].median()), "Home_division": mode("Home_division")}
    meta = {
        "baseline": baseline,
        "metrics": {"n": int(len(X)), "n_test": int(len(yte)), "auc": float(roc_auc_score(yte, p)), "accuracy": float(accuracy_score(yte, pred)),
                    "sensibilite": float(recall_score(yte, pred)), "precision": float(precision_score(yte, pred)), "f1": float(f1_score(yte, pred)),
                    "auc_cv": float(auc_cv.mean()), "auc_baseline_lr": float(roc_auc_score(yte, pb)), "auc_sans_sante": float(auc_nh)},
        "importance": imp,
        "prevalence": float(y.mean()),
        "caveat": ("La variable « état de santé » (Health_condition) sépare presque parfaitement les deux classes "
                   "(Critique : 100 % de cas, Bon : 0 %). Sans elle, l'AUC chute à environ " + f"{auc_nh:.2f}" + ". "
                   "Le jeu de données semble synthétique : à interpréter avec prudence."),
    }
    return final, meta


QUESTIONS = [
    Question("_detresse", "Avant de commencer, une question importante : avez-vous **en ce moment** des pensées de vous faire du mal ou de mettre fin à vos jours ?", "yesno", meta=True,
             hint="Vous pouvez répondre en toute confiance."),
    Question("Gender", "Vous êtes…", "choice", short="Genre", options=[("Female", "Une femme"), ("Male", "Un homme")]),
    Question("Age", "Quel âge avez-vous ?", "number", short="Âge", unit="ans", min=16, max=35, default=22),
    Question("Family_background", "Comment décririez-vous la situation financière de votre famille ?", "choice", short="Milieu familial",
             options=[("Lower Middle class", "Plutôt modeste"), ("Middle class", "Moyenne"), ("Rich class", "Aisée")]),
    Question("Relationship_status", "Quelle est votre situation amoureuse ?", "choice", short="Situation amoureuse",
             options=[("Single", "Célibataire"), ("In a Relationship", "En couple"), ("Complicated", "C'est compliqué")]),
    Question("Marital_status", "Et votre situation matrimoniale ?", "choice", short="Situation matrimoniale",
             options=[("Unmarried", "Non marié(e)"), ("Married", "Marié(e)"), ("Separated", "Séparé(e)")]),
    Question("Living_style", "Où vivez-vous pendant vos études ?", "choice", short="Logement",
             options=[("Family", "Avec ma famille"), ("Bachelor", "Seul(e) ou en colocation")]),
    Question("Current_semester", "Dans quel semestre d'études êtes-vous ?", "number", short="Semestre", unit="", min=0, max=13, default=4),
    Question("CGPA", "Quelle est votre moyenne générale actuelle ?", "number", short="Moyenne générale", unit="/20", min=8, max=20, default=14, step=0.25, decimals=2,
             hint="Sur 20, comme sur votre relevé de notes."),
    Question("friend_circle", "Avez-vous un cercle d'amis sur qui compter ?", "yesno", short="Cercle d'amis"),
    Question("Health_condition", "Comment qualifieriez-vous votre état de santé général ?", "choice", short="État de santé",
             options=[("Good", "Bon"), ("Normal", "Correct"), ("Abnormal", "Fragile"), ("Critical", "Très préoccupant")]),
]


def red_flag(a):
    if a.get("_detresse") == "oui":
        return ("Merci de me l'avoir dit, c'est courageux. Vous n'êtes pas seul(e) et votre souffrance compte. "
                "**Parlez-en dès maintenant** à une personne de confiance ou à un professionnel de santé. "
                "Si vous pensez être en danger immédiat, **appelez le 190 (SAMU)** ou rendez-vous aux urgences les plus proches.")
    return None


def conclude(dom: Domain, a: dict, flag):
    if flag:
        return Result(dom.slug, "Vous méritez du soutien, maintenant", "urgent", flag, urgent=True, orientation="Urgences / psychiatrie — SAMU 190",
                      advice=["Contactez le 190 si vous êtes en danger immédiat.", "Appelez ou rejoignez un proche de confiance, ne restez pas seul(e).",
                              "Éloignez-vous de tout ce qui pourrait vous mettre en danger.", "Un médecin de l'équipe sera informé si vous choisissez de partager cette consultation."])
    p = dom.score(a)
    lvl = level_from_prob(p)
    expl = dom.explain(a)
    head = {"faible": "Indice de détresse faible", "modere": "Indice de détresse modéré", "eleve": "Indice de détresse élevé"}[lvl]
    summ = {"faible": "Vos réponses ressemblent peu à celles d'étudiants souffrant de dépression.",
            "modere": "Certains éléments de votre profil méritent d'être abordés avec un professionnel, sans urgence.",
            "eleve": "Votre profil ressemble à celui d'étudiants souffrant de dépression. Ce n'est pas un diagnostic, mais en parler à un professionnel serait une bonne idée."}[lvl]
    adv = {"faible": ["Gardez vos routines de sommeil, d'activité physique et de lien social.", "N'hésitez pas à revenir si votre moral change."],
           "modere": ["Parlez de votre ressenti à un proche ou au service de santé universitaire.", "Surveillez votre sommeil, votre appétit et votre motivation."],
           "eleve": ["Prenez rendez-vous avec un médecin ou un psychologue.", "Parlez-en à une personne de confiance dès aujourd'hui.", "Si les idées sombres s'installent, appelez le 190."]}[lvl]
    return Result(dom.slug, head, lvl, summ, score=p, score_label="Indice de détresse", explain=expl, whatif=[], advice=adv, orientation="Psychiatrie / Psychologie")


DOMAIN = Domain(
    slug="depression", title="Santé mentale", icon="🌙", color="#E4D9FF", accent="#8E7CC3",
    tagline="Un espace pour parler de vous",
    intro=["Bonjour, je suis **Pulse** 💗 Ici, on parle de votre bien-être et de votre vie d'étudiant(e).", "Il n'y a pas de bonne ou de mauvaise réponse. Ce n'est pas un diagnostic."],
    specialty="Psychiatrie / Psychologie", model_name="LightGBM optimisé (Optuna)", dataset_name="Student Depression (4 464 étudiants)",
    questions=QUESTIONS, trainer=train, scorer=scorer, conclude=conclude, red_flag=red_flag,
)
