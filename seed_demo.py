"""Crée des comptes et consultations de démonstration (sans effet si les comptes existent déjà).

    python seed_demo.py

Comptes :  patient  → patient@pulse.demo / Patient123      médecin → medecin@pulse.demo / Medecin123
"""
import auth
import db
from domaines import DOMAINES

PATIENT = ("Amira Ben Salah", "patient@pulse.demo", "Patient123")
DOCTOR = ("Dr Karim Trabelsi", "medecin@pulse.demo", "Medecin123")

CASES = [
    ("coeur", {"_alerte": "non", "Age": 62, "Sex": "M", "ChestPainType": "ASY", "ExerciseAngina": "oui", "RestingBP": 160, "Cholesterol": 2.9, "FastingBS": "oui", "_has_ecg": "non"}, True),
    ("rein", {"age": 58, "htn": "oui", "dm": "oui", "cad": "non", "appet": "poor", "pe": "oui", "ane": "oui", "bp": 90, "_bilan": "oui", "sc": 4.2, "hemo": 9.1, "bu": 80, "al": 3, "sg": 1.01}, True),
    ("symptomes", {"_symptomes": ["high_fever", "headache", "pain_behind_the_eyes", "joint_pain", "vomiting"], "s:malaise": "oui", "s:muscle_pain": "oui"}, True),
    ("depression", {"_detresse": "non", "Gender": "Female", "Age": 21, "Family_background": "Middle class", "Relationship_status": "Single", "Marital_status": "Unmarried",
                    "Living_style": "Bachelor", "Current_semester": 4, "CGPA": 12, "friend_circle": "non", "Health_condition": "Abnormal"}, False),
]


def main():
    ids = {}
    for (n, e, p), role in ((PATIENT, "patient"), (DOCTOR, "medecin")):
        user, err = auth.register(n, e, p, role, auth.doctor_code(), "Médecine générale" if role == "medecin" else "")
        if err:
            user, _ = auth.authenticate(e, p)
        ids[role] = user["id"]
    if db.patient_consultations(ids["patient"]):
        print("Démo déjà présente.")
        return
    for slug, answers, shared in CASES:
        dom = DOMAINES[slug]
        res = dom.result(answers)
        log = [{"who": "pulse", "text": t} for t in dom.intro]
        db.save_consultation(ids["patient"], slug, answers, log, res.to_json(), res.level, res.score, shared)
        print("✓", slug, res.level)
    print("Comptes : patient@pulse.demo / Patient123  ·  medecin@pulse.demo / Medecin123")


if __name__ == "__main__":
    main()
