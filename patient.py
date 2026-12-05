"""Espace patient : historique des consultations, partage, suppression."""
from __future__ import annotations

import time
from html import escape

import streamlit as st

import auth
import db
import ui
from core import Result
from domaines import DOMAINES
from style import LEVEL_STYLE, pct


def fmt_date(ts: float) -> str:
    return time.strftime("%d/%m/%Y à %H:%M", time.localtime(ts))


def status_chip(c: dict) -> str:
    if not c["shared"]:
        return '<span class="status prive">🔒 Privée</span>'
    return '<span class="status vu">✅ Relue</span>' if c["status"] != "nouveau" else '<span class="status nouveau">⏳ En attente</span>'


def historique() -> None:
    user = auth.current_user()
    st.title("🗂️ Mon historique")
    rows = db.patient_consultations(user["id"])
    if not rows:
        st.markdown('<div class="pill-card">Vous n\'avez pas encore de consultation. Choisissez une spécialité dans le menu pour parler à Pulse 💗</div>', unsafe_allow_html=True)
        return
    names = {"tous": "Toutes les spécialités", **{k: f"{d.icon} {d.title}" for k, d in DOMAINES.items()}}
    f = st.selectbox("Filtrer", list(names), format_func=names.get, label_visibility="collapsed")
    for c in rows:
        if f != "tous" and c["domain"] != f:
            continue
        dom = DOMAINES.get(c["domain"])
        res = Result.from_json(c["result"])
        ls = LEVEL_STYLE[c["level"]]
        score = f" · {pct(c['score'])}" if c["score"] is not None else ""
        with st.expander(f"{dom.icon if dom else '🩺'}  {dom.title if dom else c['domain']} — {fmt_date(c['created_at'])} — {ls['emoji']} {ls['label']}{score}"):
            st.markdown(f'<div class="hist"><div>{status_chip(c)}</div><div class="meta">Consultation n°{c["id"]}</div></div>', unsafe_allow_html=True)
            if c["doctor_note"]:
                st.markdown(f'<div class="note-doc">👩‍⚕️ <b>Note du médecin</b> ({escape(c.get("doctor_name") or "équipe")}) :<br>{escape(c["doctor_note"])}</div>', unsafe_allow_html=True)
            ui.render_result(res, dom, c["answers"], key=f"h{c['id']}", simulate=False)
            a, b = st.columns(2)
            if c["shared"]:
                if a.button("🔒 Ne plus partager", key=f"unshare-{c['id']}", width="stretch"):
                    db.set_shared(c["id"], user["id"], False)
                    st.rerun()
            elif a.button("📨 Partager avec un médecin", key=f"share-{c['id']}", width="stretch"):
                db.set_shared(c["id"], user["id"], True)
                st.rerun()
            with b.popover("🗑️ Supprimer", width="stretch"):
                st.write("Cette consultation sera définitivement supprimée.")
                if st.button("Oui, supprimer", key=f"del-{c['id']}", type="primary"):
                    db.delete_consultation(c["id"], user["id"])
                    st.rerun()
