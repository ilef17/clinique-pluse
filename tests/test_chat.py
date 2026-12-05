"""Pilote chaque chatbot de bout en bout (comme un patient) : questions, réponses, résultat, enregistrement."""
import os
import re

import pytest
from streamlit.testing.v1 import AppTest

import auth
import db
from domaines import DOMAINES

os.environ["PULSE_TYPING_S"] = "0"
ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
SCRIPT = """
import sys; sys.path.insert(0, {root!r})
import streamlit as st
from style import inject
import chat
from domaines import DOMAINES
inject()
chat.render(DOMAINES[{slug!r}])
"""


def make_user(email="chat@x.com"):
    u, err = auth.register("Chat Tester", email, "motdepasse1")
    return u or auth.authenticate(email, "motdepasse1")[0]


def start(slug, user=None):
    at = AppTest.from_string(SCRIPT.format(root=ROOT, slug=slug), default_timeout=120)
    at.session_state["user"] = user or make_user()
    at.run()
    assert not at.exception, at.exception
    return at


def thread(at):
    return next((m.value for m in at.markdown if 'class="thread"' in m.value), "")


def last_bot(at):
    msgs = re.findall(r'class="bubble pulse[^"]*"[^>]*>(.*?)</div>', thread(at), re.S)
    return re.sub(r"<[^>]+>", "", msgs[-1]) if msgs else ""


def click(at, label):
    b = next(b for b in at.button if b.label == label)
    b.click()
    at.run()
    assert not at.exception, at.exception


def has_result(at):
    return any('class="res-card"' in m.value for m in at.markdown)


def drive(at, policy=None, max_steps=60):
    """Répond à toutes les questions : yes/no -> 'Non' (sauf politique), choix -> 1re option, nombre -> valeur proposée."""
    policy = policy or {}
    for _ in range(max_steps):
        if has_result(at):
            return at
        q = last_bot(at)
        labels = [b.label for b in at.button]
        want = next((v for k, v in policy.items() if k in q), None)
        if at.multiselect:
            at.multiselect[0].set_value(want if isinstance(want, list) else ["itching", "skin_rash"])
            click(at, "Valider ✓")
        elif "✅  Oui" in labels:
            click(at, "✅  Oui" if want == "oui" else "❌  Non")
        elif "Valider ✓" in labels:
            click(at, "Valider ✓")
        else:
            opts = [l for l in labels if not l.startswith(("↩", "↻", "🤷", "🏁", "⏭"))]
            click(at, want if want in labels else opts[0])
    raise AssertionError("le dialogue ne se termine pas")


@pytest.mark.parametrize("slug", [s for s in DOMAINES if s != "symptomes"])
def test_full_conversation_gives_explained_result(slug):
    at = start(slug)
    assert "bubble pulse" in thread(at)
    drive(at, {"Est-ce votre cas": "oui", "avez-vous **en ce moment**": "non", "en ce moment** une douleur": "non"})
    html = " ".join(m.value for m in at.markdown)
    assert 'class="res-card"' in html
    assert "Pourquoi ce résultat" in html or "non applicable" in html.lower() or "limitée" in html


def test_symptom_chatbot_is_adaptive_and_explains():
    at = start("symptomes")
    assert at.multiselect, "la 1re question propose une liste de symptômes"
    at.multiselect[0].set_value(["high_fever", "headache", "joint_pain"])
    click(at, "Valider ✓")
    q1 = last_bot(at)
    assert "aussi" in q1.lower() or "?" in q1
    drive(at)
    html = " ".join(m.value for m in at.markdown)
    assert "Pourquoi ce résultat" in html and "Autres pistes" in html


def test_urgent_flag_stops_dialogue_and_shows_190():
    at = start("coeur")
    click(at, "✅  Oui")
    assert has_result(at)
    html = " ".join(m.value for m in at.markdown)
    assert "190" in html and "urgent-banner" in html


def test_symptom_red_flag_immediate():
    at = start("symptomes")
    at.multiselect[0].set_value(["chest_pain", "breathlessness"])
    click(at, "Valider ✓")
    assert has_result(at)
    assert "190" in " ".join(m.value for m in at.markdown)


def test_undo_restores_previous_question():
    at = start("rein")
    first = last_bot(at)
    click(at, "Valider ✓")  # âge
    second = last_bot(at)
    assert first != second
    click(at, "↩ Corriger ma dernière réponse")
    assert last_bot(at) == first


def test_group_skip_skips_remaining_labs():
    at = start("rein")
    pol = {"bilan sanguin": "oui"}
    for _ in range(40):
        q = last_bot(at)
        if "Créatinine" in q:
            break
        labels = [b.label for b in at.button]
        want = pol.get(next((k for k in pol if k in q), ""), None)
        if "✅  Oui" in labels:
            click(at, "✅  Oui" if want == "oui" else "❌  Non")
        elif "Valider ✓" in labels:
            click(at, "Valider ✓")
        else:
            click(at, next(l for l in labels if not l.startswith(("↩", "↻", "🤷"))))
    assert "Créatinine" in last_bot(at)
    click(at, "⏭ Passer tout le bilan")
    assert has_result(at)


def test_share_saves_consultation_visible_to_doctor():
    user = make_user("share@x.com")
    at = start("depression", user)
    drive(at, {"en ce moment** des pensées": "non", "pensées": "non"})
    click(at, "📨  Envoyer à un médecin")
    rows = db.patient_consultations(user["id"])
    assert len(rows) == 1 and rows[0]["shared"] == 1 and rows[0]["domain"] == "depression"
    assert rows[0]["transcript"] and rows[0]["answers"]
    assert rows[0]["id"] in [r["id"] for r in db.shared_consultations()]


def test_keep_private_not_in_doctor_queue():
    user = make_user("priv@x.com")
    at = start("narcolepsie", user)
    drive(at)
    click(at, "🔒  Garder pour moi")
    rows = db.patient_consultations(user["id"])
    assert rows and rows[0]["shared"] == 0
    assert rows[0]["id"] not in [r["id"] for r in db.shared_consultations()]


def test_user_text_is_escaped():
    from chat import thread_html
    h = thread_html([{"who": "me", "text": "<script>alert(1)</script>"}], 0)
    assert "<script>" not in h and "&lt;script&gt;" in h
