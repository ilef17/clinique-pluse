"""Diabétologie — risque de réadmission < 30 jours (XGBoost, notebook WOOOOOOOOO / UCI Diabetes 130-US)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, recall_score, precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

import core
from core import Result
from .base import Domain, Question

NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
       "number_emergency", "number_inpatient", "number_diagnoses", "age_years"]
CAT = ["gender", "admission_type", "discharge", "diag_group", "A1Cresult", "max_glu_serum", "insulin", "change", "diabetesMed"]
LABELS = {"time_in_hospital": "Durée du séjour", "num_lab_procedures": "Examens de labo", "num_procedures": "Actes réalisés", "num_medications": "Médicaments",
          "number_outpatient": "Consultations externes (1 an)", "number_emergency": "Passages aux urgences (1 an)", "number_inpatient": "Hospitalisations (1 an)",
          "number_diagnoses": "Nombre de diagnostics", "age_years": "Âge", "gender": "Genre", "admission_type": "Mode d'admission", "discharge": "Destination de sortie",
          "diag_group": "Diagnostic principal", "A1Cresult": "HbA1c", "max_glu_serum": "Glycémie sérique max", "insulin": "Insuline", "change": "Changement de traitement", "diabetesMed": "Traitement antidiabétique"}


def icd_group(code) -> str:
    if code is None or (isinstance(code, float) and np.isnan(code)) or code == "?":
        return "Autre"
    s = str(code)
    if s.startswith(("V", "E")):
        return "Autre"
    try:
        v = float(s)
    except ValueError:
        return "Autre"
    if 250 <= v < 251:
        return "Diabète"
    if 390 <= v <= 459 or v == 785:
        return "Circulatoire"
    if 460 <= v <= 519 or v == 786:
        return "Respiratoire"
    if 520 <= v <= 579 or v == 787:
        return "Digestif"
    if 800 <= v <= 999:
        return "Traumatisme"
    if 710 <= v <= 739:
        return "Ostéo-articulaire"
    if 580 <= v <= 629 or v == 788:
        return "Génito-urinaire"
    if 140 <= v <= 239:
        return "Tumeurs"
    return "Autre"


ADM = {1: "urgence", 2: "urgence", 7: "urgence", 3: "programmee", 4: "programmee", 5: "autre", 6: "autre", 8: "autre"}
DIS = {1: "domicile", 6: "soins_domicile", 8: "soins_domicile", 3: "ssr", 2: "etablissement", 4: "etablissement", 5: "etablissement",
       15: "etablissement", 22: "ssr", 23: "ssr", 24: "ssr", 27: "etablissement", 28: "etablissement", 29: "etablissement", 30: "etablissement"}
AGE = {"[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95}


def _load():
    d = pd.read_csv(core.DATA / "diabetic_data.csv", na_values=["?"], keep_default_na=False)
    # « None » est une vraie modalité (test non réalisé), pas une valeur manquante : on la renomme
    d["A1Cresult"] = d["A1Cresult"].replace({"None": "non_fait"}).fillna("non_fait")
    d["max_glu_serum"] = d["max_glu_serum"].replace({"None": "non_fait"}).fillna("non_fait")
    d = d[~d["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]  # décès / soins palliatifs : pas de réadmission possible
    d = d[d["gender"].isin(["Male", "Female"])].dropna(subset=["age"])
    out = pd.DataFrame(
        {
            "time_in_hospital": d["time_in_hospital"], "num_lab_procedures": d["num_lab_procedures"], "num_procedures": d["num_procedures"],
            "num_medications": d["num_medications"], "number_outpatient": d["number_outpatient"], "number_emergency": d["number_emergency"],
            "number_inpatient": d["number_inpatient"], "number_diagnoses": d["number_diagnoses"], "age_years": d["age"].map(AGE),
            "gender": d["gender"], "admission_type": d["admission_type_id"].map(ADM).fillna("autre"),
            "discharge": d["discharge_disposition_id"].map(DIS).fillna("etablissement"), "diag_group": d["diag_1"].map(icd_group),
            "A1Cresult": d["A1Cresult"], "max_glu_serum": d["max_glu_serum"], "insulin": d["insulin"], "change": d["change"], "diabetesMed": d["diabetesMed"],
        }
    )
    y = (d["readmitted"] == "<30").astype(int)
    return out[NUM + CAT], y, d["patient_nbr"].values


def _to_frame(rows):
    recs = []
    for r in rows:
        d = {k: r[k] for k in NUM if k != "age_years"}
        d["age_years"] = float(r["age_years"])
        for c in CAT:
            d[c] = r[c]
        recs.append(d)
    return pd.DataFrame.from_records(recs)[NUM + CAT]


class Calibre:
    """XGBoost + calibration isotonique : la probabilité affichée est une vraie fréquence observée."""

    def __init__(self, pipe, iso):
        self.pipe, self.iso = pipe, iso

    def predict_proba_pos(self, X):
        return self.iso.predict(self.pipe.predict_proba(X)[:, 1])


def scorer(model, rows):
    return model.predict_proba_pos(_to_frame(rows))


def train():
    X, y, groups = _load()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups=groups))
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    pre = ColumnTransformer([("num", "passthrough", NUM), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    xgb = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=0.8, scale_pos_weight=spw,
                        objective="binary:logistic", eval_metric="logloss", random_state=42, n_jobs=-1)
    pipe = Pipeline([("pre", pre), ("xgb", xgb)]).fit(Xtr, ytr)
    raw = pipe.predict_proba(Xte)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, yte.values)
    model = Calibre(pipe, iso)
    cal = model.predict_proba_pos(Xte)
    thr = float(np.quantile(raw, 0.62))  # seuil « dépistage » : ~38 % des patients signalés (comme le rappel ≈ 0,6 du notebook)
    flag = raw >= thr
    idx = np.random.default_rng(0).choice(len(Xte), size=min(6000, len(Xte)), replace=False)
    imp = core.permutation_importance_table(lambda d: pipe.predict_proba(d)[:, 1], Xte.iloc[idx].copy(), yte.iloc[idx].values, NUM + CAT, n_repeats=3)
    for it in imp["items"]:
        it["label"] = LABELS.get(it["feature"], it["feature"])
    mode = lambda c: X[c].mode()[0]
    baseline = {c: float(X[c].median()) for c in NUM}
    baseline.update({c: mode(c) for c in CAT})
    meta = {
        "baseline": baseline,
        "metrics": {"n": int(len(X)), "n_patients": int(len(np.unique(groups))), "n_test": int(len(yte)), "prevalence": float(y.mean()),
                    "roc_auc": float(roc_auc_score(yte, raw)), "pr_auc": float(average_precision_score(yte, raw)),
                    "recall": float(recall_score(yte, flag)), "precision": float(precision_score(yte, flag)), "seuil_depistage": thr,
                    "p_q30": float(np.quantile(cal, 0.30)), "p_q75": float(np.quantile(cal, 0.75)), "p_q95": float(np.quantile(cal, 0.95))},
        "importance": imp,
        "prevalence": float(y.mean()),
        "caveat": "Prédire une réadmission à 30 jours est difficile (AUC ≈ 0,65) : ce score aide à prioriser le suivi, il ne prédit pas un événement certain.",
    }
    return model, meta


APPL = lambda a: a.get("_applicable") == "oui"
OPT = lambda **k: k
QUESTIONS = [
    Question("_applicable", "Ce module concerne les personnes **diabétiques qui ont été hospitalisées**. Est-ce votre cas (hospitalisation récente ou en cours) ?", "yesno", meta=True),
    Question("age_years", "Quel âge avez-vous ?", "number", short="Âge", unit="ans", min=5, max=99, default=62, show_if=APPL),
    Question("gender", "Vous êtes…", "choice", short="Genre", options=[("Female", "Une femme"), ("Male", "Un homme")], show_if=APPL),
    Question("admission_type", "Comment avez-vous été admis(e) à l'hôpital ?", "choice", short="Mode d'admission",
             options=[("urgence", "En urgence"), ("programmee", "Hospitalisation programmée"), ("autre", "Autre / je ne sais pas")], show_if=APPL),
    Question("diag_group", "Quelle était la cause principale de l'hospitalisation ?", "choice", short="Diagnostic principal", show_if=APPL,
             options=[("Diabète", "Le diabète lui-même"), ("Circulatoire", "Cœur / circulation"), ("Respiratoire", "Poumons / respiration"), ("Digestif", "Digestif"),
                      ("Génito-urinaire", "Reins / urinaire"), ("Traumatisme", "Traumatisme / fracture"), ("Ostéo-articulaire", "Os / articulations"), ("Tumeurs", "Tumeur"), ("Autre", "Autre cause")]),
    Question("time_in_hospital", "Combien de jours a duré (ou durera) l'hospitalisation ?", "number", short="Durée du séjour", unit="jours", min=1, max=14, default=4, show_if=APPL),
    Question("number_diagnoses", "Combien de diagnostics différents figurent dans votre dossier ?", "number", short="Nombre de diagnostics", unit="", min=1, max=16, default=7, skippable=True, show_if=APPL),
    Question("num_medications", "Combien de médicaments différents prenez-vous ou avez-vous reçus ?", "number", short="Nombre de médicaments", unit="", min=1, max=80, default=15, skippable=True, show_if=APPL),
    Question("num_procedures", "Combien d'actes (opérations, endoscopies…) avez-vous eus pendant ce séjour ?", "number", short="Actes réalisés", unit="", min=0, max=6, default=0, skippable=True, show_if=APPL),
    Question("num_lab_procedures", "Combien d'examens de laboratoire environ vous a-t-on faits ?", "number", short="Examens de labo", unit="", min=1, max=130, default=43, skippable=True, show_if=APPL),
    Question("number_inpatient", "Sur la dernière année, combien de fois avez-vous été hospitalisé(e) auparavant ?", "number", short="Hospitalisations (1 an)", unit="fois", min=0, max=15, default=0, show_if=APPL),
    Question("number_emergency", "Combien de passages aux urgences avez-vous eus cette dernière année ?", "number", short="Passages aux urgences (1 an)", unit="fois", min=0, max=20, default=0, show_if=APPL),
    Question("number_outpatient", "Combien de consultations externes avez-vous eues cette dernière année ?", "number", short="Consultations externes (1 an)", unit="fois", min=0, max=30, default=0, show_if=APPL),
    Question("discharge", "Où allez-vous après l'hôpital ?", "choice", short="Destination de sortie", show_if=APPL,
             options=[("domicile", "À domicile"), ("soins_domicile", "À domicile avec soins infirmiers"), ("ssr", "Centre de soins / rééducation"), ("etablissement", "Un autre établissement")]),
    Question("A1Cresult", "Quel était votre dernier résultat d'HbA1c ?", "choice", short="HbA1c", skippable=True, show_if=APPL,
             options=[("non_fait", "Pas mesurée"), ("Norm", "Normale (< 7 %)"), (">7", "Entre 7 et 8 %"), (">8", "Supérieure à 8 %")]),
    Question("max_glu_serum", "Et votre glycémie maximale pendant le séjour ?", "choice", short="Glycémie sérique max", skippable=True, show_if=APPL,
             options=[("non_fait", "Pas mesurée"), ("Norm", "Normale"), (">200", "Plus de 2 g/L"), (">300", "Plus de 3 g/L")]),
    Question("insulin", "Prenez-vous de l'insuline ?", "choice", short="Insuline", show_if=APPL,
             options=[("No", "Non"), ("Steady", "Oui, dose stable"), ("Up", "Oui, dose augmentée"), ("Down", "Oui, dose diminuée")]),
    Question("diabetesMed", "Prenez-vous un traitement antidiabétique (comprimés ou insuline) ?", "yesno", short="Traitement antidiabétique", show_if=APPL),
    Question("change", "Votre traitement antidiabétique a-t-il été modifié pendant le séjour ?", "yesno", short="Changement de traitement", show_if=APPL),
]
# valeurs « oui/non » -> modalités du jeu de données
_YN = {"diabetesMed": ("Yes", "No"), "change": ("Ch", "No")}


def _scorer_yn(model, rows):
    fixed = []
    for r in rows:
        r = dict(r)
        for k, (y, n) in _YN.items():
            if r[k] in ("oui", "non"):
                r[k] = y if r[k] == "oui" else n
        fixed.append(r)
    return scorer(model, fixed)


def conclude(dom: Domain, a: dict, flag):
    if a.get("_applicable") == "non":
        return Result(dom.slug, "Module non applicable", "faible", "Ce module estime le risque de **réadmission après une hospitalisation chez un patient diabétique**. "
                      "Vos réponses indiquent que ce n'est pas votre situation. Essayez un autre domaine.", orientation="—", advice=["Choisissez un autre domaine dans le menu."])
    p = dom.score(a)
    m = dom.meta["metrics"]
    # bornes lisibles : sous le 30e centile des scores = faible ; au-delà de 16 % (≈ 1,4× la moyenne) = élevé
    lvl = "faible" if p < m["p_q30"] else ("modere" if p < 0.16 else "eleve")
    expl = dom.explain(a)
    prev = m["prevalence"]
    head = {"faible": "Risque de réadmission faible", "modere": "Risque de réadmission modéré", "eleve": "Risque de réadmission élevé"}[lvl]
    summ = (f"Environ **{p*100:.0f} %** de patients au profil comparable ont été réhospitalisés en moins de 30 jours (moyenne générale : {prev*100:.0f} %). "
            "Ce score sert à prioriser le suivi après la sortie.")
    adv = {"faible": ["Respectez votre traitement et votre suivi habituel.", "Prévoyez tout de même une consultation de contrôle après la sortie."],
           "modere": ["Prenez un rendez-vous de suivi dans les 2 semaines suivant la sortie.", "Demandez une explication claire de votre traitement avant de partir."],
           "eleve": ["Demandez un suivi rapproché (appel ou consultation sous 7 jours).", "Faites vérifier avec l'équipe soignante la liste de vos médicaments et votre glycémie.", "Sachez quels signes doivent vous faire revenir : glycémie incontrôlée, soif intense, vomissements, malaise."]}[lvl]
    return Result(dom.slug, head, lvl, summ, score=p, score_label="Risque de réadmission < 30 jours", explain=expl, whatif=[], advice=adv, orientation="Diabétologie / Endocrinologie")


DOMAIN = Domain(
    slug="diabete", title="Diabète", icon="🩸", color="#FFE5B4", accent="#E3A04B",
    tagline="Après l'hôpital : éviter le retour",
    intro=["Bonjour, je suis **Pulse** 💗 Je vais estimer le risque de retour à l'hôpital après une hospitalisation liée au diabète.", "Vos réponses restent confidentielles. Vous pouvez passer ce que vous ne savez pas."],
    specialty="Diabétologie / Endocrinologie", model_name="XGBoost + calibration (réadmission < 30 jours)", dataset_name="Diabetes 130-US Hospitals (≈ 100 000 séjours)",
    questions=QUESTIONS, trainer=train, scorer=_scorer_yn, conclude=conclude,
)
