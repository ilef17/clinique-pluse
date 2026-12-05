"""Clinique Pulse — plateforme hospitalière pastel : connexion (patients / médecins), un chatbot par spécialité, résultats expliqués.

Lancer :  streamlit run app.py
Ajouter une spécialité : créer domaines/<nom>.py (voir domaines/coeur.py) puis l'ajouter à domaines/__init__.py.
"""
from html import escape
from pathlib import Path

import streamlit as st

import auth
import chat
import home as home_ui
import medecin
import patient
from domaines import DOMAINES
from style import inject

LOGO = str(Path(__file__).resolve().parent / "assets" / "logo.svg")

st.set_page_config(page_title="Clinique Pulse", page_icon="💗", layout="wide")
inject()


def _domain_page(dom):
    def page():
        if dom._cache is None:
            with st.spinner("Pulse prépare ses outils (premier lancement, quelques secondes)…"):
                dom.load()
        chat.render(dom)

    page.__name__ = f"page_{dom.slug}"
    return page


PAGES = {d.slug: st.Page(_domain_page(d), title=d.title, icon=d.icon, url_path=d.slug) for d in DOMAINES.values()}
DOCTOR_PAGES = {
    "dashboard": st.Page(medecin.tableau_de_bord, title="Tableau de bord", icon="📊", url_path="tableau-de-bord"),
    "consultations": st.Page(medecin.consultations, title="Consultations", icon="📥", url_path="consultations"),
    "patients": st.Page(medecin.patients, title="Patients", icon="🧑‍🤝‍🧑", url_path="patients"),
}


def accueil():
    home_ui.render(auth.current_user(), DOMAINES, PAGES, DOCTOR_PAGES)


home_page = st.Page(accueil, title="Accueil", icon="🏠", default=True, url_path="accueil")
history_page = st.Page(patient.historique, title="Mon historique", icon="🗂️", url_path="historique")

user = auth.current_user()
if user is None:
    st.navigation([st.Page(auth.login_page, title="Connexion", url_path="connexion")], position="hidden").run()
else:
    st.logo(LOGO, size="large")
    if user["role"] == "medecin":
        nav = st.navigation({"": [home_page], "Équipe médicale": list(DOCTOR_PAGES.values())})
    else:
        nav = st.navigation({"": [home_page], "Parler à Pulse": list(PAGES.values()), "Mon espace": [history_page]})
    nav.run()
    with st.sidebar:
        with st.container(key="usercard"):
            role = f'<span class="role-tag doc">👩‍⚕️ Médecin{(" · " + escape(user["specialite"])) if user.get("specialite") else ""}</span>' if user["role"] == "medecin" else '<span class="role-tag">💗 Patient(e)</span>'
            st.markdown(f'<div class="user-chip"><div class="user-avatar">{escape(user["name"][:1].upper())}</div><div class="user-info">'
                        f'<div class="user-name">{escape(user["name"])}</div><div class="user-mail">{escape(user["email"])}</div>{role}</div></div>', unsafe_allow_html=True)
            if st.button("Se déconnecter", icon=":material/logout:", width="stretch", key="signout"):
                auth.logout()
                st.rerun()
