"""Authentification : comptes SQLite, mots de passe hachés (scrypt, bibliothèque standard), deux rôles.

- `patient`  : lance des consultations avec Pulse, consulte son historique, choisit de partager ou non avec l'équipe médicale.
- `medecin`  : voit uniquement les consultations PARTAGÉES, ajoute une note, marque « vu / suivi ».
L'inscription d'un médecin exige un code d'invitation (variable d'environnement DOCTOR_CODE, défaut : PULSE-MEDECIN).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time

import streamlit as st

import db

MAX_ATTEMPTS, LOCK_SECONDS = 5, 300  # 5 erreurs -> compte bloqué 5 minutes
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")
_SCRYPT = dict(n=2**14, r=8, p=1, dklen=32)


def doctor_code() -> str:
    """Code d'invitation des médecins : variable d'environnement, sinon Secrets Streamlit, sinon valeur par défaut."""
    code = os.environ.get("DOCTOR_CODE")
    if not code:
        try:
            code = st.secrets.get("DOCTOR_CODE")
        except Exception:  # pas de fichier secrets.toml
            code = None
    return str(code) if code else "PULSE-MEDECIN"


def _hash(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def _verify(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$")
        expected = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT)
    except ValueError:
        return False
    return hmac.compare_digest(expected, bytes.fromhex(digest))


def check_password(password: str) -> str | None:
    if len(password) < 8:
        return "Le mot de passe doit contenir au moins 8 caractères."
    if not (re.search(r"[A-Za-z]", password) and re.search(r"\d", password)):
        return "Le mot de passe doit contenir au moins une lettre et un chiffre."
    return None


def _user(row) -> dict:
    return {"id": row["id"], "name": row["name"], "email": row["email"], "role": row["role"], "specialite": row["specialite"]}


def register(name: str, email: str, password: str, role: str = "patient", code: str = "", specialite: str = ""):
    """Crée un compte. Retourne (utilisateur, None) ou (None, message d'erreur)."""
    name, email = name.strip(), email.strip().lower()
    if len(name) < 2:
        return None, "Indiquez votre nom."
    if not _EMAIL.match(email):
        return None, "Indiquez une adresse e-mail valide."
    if (err := check_password(password)):
        return None, err
    if role not in ("patient", "medecin"):
        return None, "Rôle invalide."
    if role == "medecin" and not hmac.compare_digest(code.strip().encode(), doctor_code().encode()):
        return None, "Code d'invitation médecin incorrect."
    with db.con() as c:
        try:
            cur = c.execute("INSERT INTO users (email, name, role, specialite, pw_hash, created_at) VALUES (?,?,?,?,?,?)",
                            (email, name, role, specialite.strip() if role == "medecin" else "", _hash(password), time.time()))
        except sqlite3.IntegrityError:
            return None, "Un compte existe déjà avec cet e-mail. Connectez-vous plutôt."
    return {"id": cur.lastrowid, "name": name, "email": email, "role": role, "specialite": specialite.strip() if role == "medecin" else ""}, None


def authenticate(email: str, password: str):
    """Vérifie les identifiants. Retourne (utilisateur, None) ou (None, message d'erreur)."""
    email = email.strip().lower()
    bad = "E-mail ou mot de passe incorrect."
    with db.con() as c:
        row = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if row is None:
            _hash(password)  # même coût que le compte existe ou non
            return None, bad
        if row["locked_until"] > time.time():
            minutes = int((row["locked_until"] - time.time()) // 60) + 1
            return None, f"Trop de tentatives. Réessayez dans {minutes} min."
        if not _verify(password, row["pw_hash"]):
            failed = row["failed"] + 1
            locked = time.time() + LOCK_SECONDS if failed >= MAX_ATTEMPTS else 0
            c.execute("UPDATE users SET failed = ?, locked_until = ? WHERE id = ?", (0 if locked else failed, locked, row["id"]))
            return None, bad
        c.execute("UPDATE users SET failed = 0, locked_until = 0 WHERE id = ?", (row["id"],))
    return _user(row), None


# ----------------------------------------------------------------------------- session
def current_user() -> dict | None:
    return st.session_state.get("user")


def logout() -> None:
    st.session_state.clear()


def is_doctor() -> bool:
    u = current_user()
    return bool(u and u["role"] == "medecin")


PANEL = """<div class="auth-panel">
<div class="brand"><span class="brand-heart">💗</span> Clinique Pulse</div>
<svg class="ecg" viewBox="0 0 300 60" preserveAspectRatio="none"><path class="ecg-line" d="M0 30 H70 L82 30 L92 8 L104 52 L114 30 H170 L180 30 L190 14 L200 44 L210 30 H300"/></svg>
<div class="pitch">Une assistante santé qui vous écoute, et des médecins qui vous suivent.</div>
<ul><li>🩺 <b>Pulse</b> vous pose les bonnes questions, spécialité par spécialité</li>
<li>🔍 Chaque résultat est <b>expliqué</b> : vous voyez ce qui l'a fait varier</li>
<li>🔒 Vous choisissez de <b>partager ou non</b> avec l'équipe médicale</li></ul>
<div class="foot">Ne remplace pas un avis médical</div></div>"""


def login_page() -> None:
    """Écran de connexion / création de compte (seule page visible avant connexion)."""
    st.markdown("<style>[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'] {display:none}</style>", unsafe_allow_html=True)
    left, right = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with left:
        st.markdown(PANEL, unsafe_allow_html=True)
    with right:
        st.markdown('<p class="auth-title">Bienvenue 💗</p><p class="auth-sub">Connectez-vous pour parler à Pulse, ou créez votre compte.</p>', unsafe_allow_html=True)
        t1, t2 = st.tabs(["Se connecter", "Créer un compte"])
        with t1, st.form("login_form", border=False):
            email = st.text_input("E-mail", key="login_email", autocomplete="email")
            password = st.text_input("Mot de passe", type="password", key="login_password")
            if st.form_submit_button("Se connecter", type="primary", width="stretch"):
                user, err = authenticate(email, password)
                if err:
                    st.error(err)
                else:
                    st.session_state["user"] = user
                    st.rerun()
        with t2:
            role_label = st.radio("Je suis…", ["Patient(e)", "Médecin"], horizontal=True, key="signup_role")
            with st.form("signup_form", border=False):
                name = st.text_input("Nom complet", key="signup_name", autocomplete="name")
                email = st.text_input("E-mail", key="signup_email", autocomplete="email")
                spec, code = "", ""
                if role_label == "Médecin":
                    spec = st.text_input("Spécialité", key="signup_spec", placeholder="Ex. Cardiologie")
                    code = st.text_input("Code d'invitation médecin", type="password", key="signup_code", help="Fourni par l'administrateur de la plateforme.")
                password = st.text_input("Mot de passe", type="password", key="signup_password", help="Au moins 8 caractères, avec une lettre et un chiffre.")
                confirm = st.text_input("Confirmer le mot de passe", type="password", key="signup_confirm")
                if st.form_submit_button("Créer mon compte", type="primary", width="stretch"):
                    if password != confirm:
                        st.error("Les deux mots de passe ne correspondent pas.")
                    else:
                        user, err = register(name, email, password, "medecin" if role_label == "Médecin" else "patient", code, spec)
                        if err:
                            st.error(err)
                        else:
                            st.session_state["user"] = user
                            st.rerun()