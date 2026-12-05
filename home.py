"""Page d'accueil : héros animé + cartes des spécialités (patient) ou tableau d'accueil (médecin)."""
from __future__ import annotations

from html import escape

import streamlit as st

import db
from style import ECG_SVG


def render(user: dict, domains: dict, pages: dict, doctor_pages: dict | None = None) -> None:
    first = escape(user["name"].split()[0])
    if user["role"] == "medecin":
        s = db.stats()
        st.markdown(f'<div class="hero"><div class="pulse">👩‍⚕️</div><h1>Bonjour Dr {first}</h1>'
                    f'<p>Voici l\'état de la file de consultations partagées par les patients.</p>{ECG_SVG}</div>', unsafe_allow_html=True)
        c = st.columns(4)
        c[0].metric("À relire", s["nouveaux"])
        c[1].metric("Urgentes à relire", s["urgents"])
        c[2].metric("Consultations partagées", s["total"])
        c[3].metric("Patients suivis", s["patients"])
        st.markdown('<div class="sec">🧭 Accès rapide</div>', unsafe_allow_html=True)
        cols = st.columns(len(doctor_pages or {}) or 1)
        for col, (slug, pg) in zip(cols, (doctor_pages or {}).items()):
            with col:
                st.page_link(pg, width="stretch")
        return
    st.markdown(f'<div class="hero"><div class="pulse">💗</div><h1>Bonjour {first} 👋</h1>'
                f'<p>Je suis <b>Pulse</b>, votre assistante santé. Choisissez une spécialité : je vous poserai quelques questions, '
                f'puis je vous expliquerai <b>pourquoi</b> j\'arrive à ce résultat.</p>{ECG_SVG}</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec">🩺 Par quoi commençons-nous ?</div>', unsafe_allow_html=True)
    items = list(domains.values())
    for r in range(0, len(items), 3):
        cols = st.columns(3, gap="medium")
        for i, (col, d) in enumerate(zip(cols, items[r:r + 3])):
            with col:
                demo = ""
                st.markdown(f'<div class="dom-card" style="background:linear-gradient(145deg,{d.color},#fff 140%);animation-delay:{(r+i)*0.08:.2f}s">'
                            f'<div class="em">{d.icon}</div><h3>{escape(d.title)}{demo}</h3><div class="tag">{escape(d.tagline)}</div>'
                            f'<span class="mod">💬 Conversation guidée</span></div>', unsafe_allow_html=True)
                st.page_link(pages[d.slug], label="Parler à Pulse", icon="💬", width="stretch")
    st.markdown('<div class="disclaimer">🔒 Vos réponses ne sont visibles par un médecin que si vous choisissez de les lui envoyer. '
                'Cet outil ne remplace pas une consultation médicale.</div>', unsafe_allow_html=True)
