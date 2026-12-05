"""Pages patient et médecin, et application complète (connexion -> navigation)."""
import os

from streamlit.testing.v1 import AppTest

import auth
import db
from domaines import DOMAINES

ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
PAGE = """
import sys; sys.path.insert(0, {root!r})
import streamlit as st
from style import inject
inject()
import {mod}
{mod}.{fn}()
"""


def seed():
    p, _ = auth.register("Pat Seed", "seed-p@x.com", "motdepasse1")
    d, _ = auth.register("Doc Seed", "seed-d@x.com", "motdepasse1", "medecin", auth.doctor_code(), "Cardiologie")
    if p is None:
        p, d = auth.authenticate("seed-p@x.com", "motdepasse1")[0], auth.authenticate("seed-d@x.com", "motdepasse1")[0]
    if not db.patient_consultations(p["id"]):
        cases = [("coeur", {"_alerte": "non", "Age": 62, "Sex": "M", "ChestPainType": "ASY", "ExerciseAngina": "oui", "RestingBP": 160, "Cholesterol": 2.9, "FastingBS": "oui", "_has_ecg": "non"}, True),
                 ("symptomes", {"_symptomes": ["high_fever", "headache", "joint_pain"], "s:vomiting": "oui"}, True),
                 ("depression", {"_detresse": "oui"}, True), ("rein", {"age": 50, "htn": "oui", "dm": "non", "cad": "non", "appet": "good", "pe": "non", "ane": "non", "_bilan": "non"}, False)]
        for slug, a, sh in cases:
            r = DOMAINES[slug].result(a)
            db.save_consultation(p["id"], slug, a, [{"who": "pulse", "text": "Bonjour"}, {"who": "me", "text": "Oui"}], r.to_json(), r.level, r.score, sh)
    return p, d


def run(mod, fn, user):
    at = AppTest.from_string(PAGE.format(root=ROOT, mod=mod, fn=fn), default_timeout=120)
    at.session_state["user"] = user
    at.run()
    assert not at.exception, at.exception
    return at


def test_patient_history_page():
    p, _ = seed()
    at = run("patient", "historique", p)
    assert len(at.expander) >= 4
    # partager la consultation privée
    btn = next(b for b in at.button if b.label == "📨 Partager avec un médecin")
    btn.click(); at.run()
    assert not at.exception
    assert len([r for r in db.shared_consultations() if r["patient_id"] == p["id"]]) == 4


def test_doctor_pages_render():
    _, d = seed()
    for fn in ("tableau_de_bord", "consultations", "patients"):
        run("medecin", fn, d)


def test_doctor_review_flow():
    p, d = seed()
    at = run("medecin", "consultations", d)
    cid = at.selectbox(key="f-open").value
    at.text_area[0].set_value("Contrôle tension dans 48 h")
    next(b for b in at.button if b.label == "Enregistrer la relecture").click()
    at.run()
    assert not at.exception, at.exception
    c = db.get_consultation(cid)
    assert c["doctor_note"] == "Contrôle tension dans 48 h" and c["status"] != "nouveau" and c["doctor_id"] == d["id"]


def test_full_app_login_and_roles():
    seed()
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
    assert not at.exception
    at.text_input(key="login_email").input("seed-p@x.com"); at.text_input(key="login_password").input("motdepasse1")
    next(b for b in at.button if b.label == "Se connecter").click(); at.run()
    assert not at.exception, at.exception
    assert any("Bonjour Pat" in m.value for m in at.markdown)
    at2 = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120)
    at2.session_state["user"] = auth.authenticate("seed-d@x.com", "motdepasse1")[0]
    at2.run()
    assert not at2.exception, at2.exception
    assert any("Bonjour Dr" in m.value for m in at2.markdown)
    assert any(m.label == "À relire" for m in at2.metric)
