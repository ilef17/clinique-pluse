"""Modèles + XAI : chaque domaine s'entraîne, prédit, et l'explication est cohérente (propriété d'efficacité de Shapley)."""
import numpy as np
import pytest

from domaines import DOMAINES

CASES = {
    "coeur": {"_alerte": "non", "Age": 62, "Sex": "M", "ChestPainType": "ASY", "ExerciseAngina": "oui", "RestingBP": 160, "Cholesterol": 2.9, "FastingBS": "oui", "_has_ecg": "non"},
    "rein": {"age": 58, "htn": "oui", "dm": "oui", "cad": "non", "appet": "poor", "pe": "oui", "ane": "oui", "bp": 90, "_bilan": "oui", "sc": 4.2, "hemo": 9.1, "bu": 80},
    "depression": {"_detresse": "non", "Gender": "Female", "Age": 21, "Family_background": "Middle class", "Relationship_status": "Single", "Marital_status": "Unmarried",
                   "Living_style": "Bachelor", "Current_semester": 4, "CGPA": 12, "friend_circle": "non", "Health_condition": "Abnormal"},
    "diabete": {"_applicable": "oui", "age_years": 70, "gender": "Female", "admission_type": "urgence", "diag_group": "Circulatoire", "time_in_hospital": 8, "number_inpatient": 3,
                "number_emergency": 2, "number_outpatient": 0, "discharge": "ssr", "insulin": "Up", "diabetesMed": "oui", "change": "oui"},
    "narcolepsie": {"_somnolence": "non", "age": 24, "sexe": "F", "epworth": 18, "attaques_par_jour": 4, "siestes_reposantes": "oui", "cataplexie": "frequente", "hallucinations": "oui"},
    "symptomes": {"_symptomes": ["high_fever", "headache", "pain_behind_the_eyes", "joint_pain"], "s:vomiting": "oui", "s:malaise": "non"},
}


@pytest.mark.parametrize("slug", list(DOMAINES))
def test_result_and_xai_additivity(slug):
    d = DOMAINES[slug]
    r = d.result(CASES[slug])
    assert r.headline and r.level in ("faible", "modere", "eleve", "urgent")
    assert r.score is None or 0 <= r.score <= 1
    ex = r.explain
    assert ex["items"], "une explication est attendue"
    # additivité : référence + somme des contributions = résultat
    assert abs(ex["base"] + sum(i["delta"] for i in ex["items"]) - ex["final"]) < 1e-9
    if slug != "symptomes":  # pour les symptômes, la cible du XAI est la maladie principale
        assert abs(ex["final"] - r.score) < 1e-6


def test_direction_of_effect_makes_sense():
    d = DOMAINES["rein"]
    low = d.score({**CASES["rein"], "sc": 0.8, "hemo": 15.0, "bu": 25, "htn": "non", "dm": "non", "ane": "non", "pe": "non", "appet": "good"})
    high = d.score(CASES["rein"])
    assert high > low + 0.3
    s = DOMAINES["coeur"]
    assert s.score(CASES["coeur"]) > s.score({**CASES["coeur"], "ChestPainType": "ATA", "ExerciseAngina": "non", "Sex": "F", "Age": 35})


def test_red_flags():
    assert DOMAINES["coeur"].result({"_alerte": "oui"}).urgent
    assert DOMAINES["depression"].result({"_detresse": "oui"}).urgent
    s = DOMAINES["symptomes"]
    assert s.red_flag({"_symptomes": ["chest_pain", "breathlessness"]})
    assert s.red_flag({"_symptomes": ["slurred_speech"]})
    assert not s.red_flag({"_symptomes": ["cough", "runny_nose"]})
    assert s.result({"_symptomes": ["chest_pain", "sweating"]}).urgent


def test_kidney_without_labs_is_not_alarming():
    r = DOMAINES["rein"].result({"age": 30, "htn": "non", "dm": "non", "cad": "non", "appet": "good", "pe": "non", "ane": "non", "_bilan": "non"})
    assert "limitée" in r.headline and r.level != "eleve"


def test_diabetes_not_applicable():
    r = DOMAINES["diabete"].result({"_applicable": "non"})
    assert "non applicable" in r.headline.lower() and r.score is None


def test_adaptive_dialogue_terminates_and_never_repeats():
    d = DOMAINES["symptomes"]
    a = {"_symptomes": ["cough", "fatigue"]}
    seen = set()
    for _ in range(20):
        q = d.next_question(a)
        if q is None:
            break
        assert q.key not in seen and q.key not in {f"s:{s}" for s in a["_symptomes"]}
        seen.add(q.key)
        a[q.key] = "non"
    assert len(seen) <= 10
    assert d.next_question({**a, "_stop": "oui"}) is None


def test_questions_conditional_and_complete():
    for slug, d in DOMAINES.items():
        if d.adaptive:
            continue
        a, n = {}, 0
        while (q := d.next_question(a)) is not None and n < 60:
            assert q.text and q.kind in ("choice", "yesno", "number", "multi")
            if q.kind == "choice":
                assert q.options
            a[q.key] = None if q.skippable else ("oui" if q.kind == "yesno" else (q.options[0][0] if q.kind == "choice" else (q.default if q.default is not None else q.min)))
            n += 1
        assert n < 60, f"{slug}: boucle de questions"
        d.result({k: v for k, v in a.items() if k != "_alerte" and k != "_detresse"} | ({"_alerte": "non"} if "_alerte" in a else {}) | ({"_detresse": "non"} if "_detresse" in a else {}))
