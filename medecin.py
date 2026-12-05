"""Espace médecin : tableau de bord, relecture des consultations partagées, suivi des patients."""
from __future__ import annotations

import time
from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import auth
import db
import ui
from core import Result
from domaines import DOMAINES
from patient import fmt_date
from style import LEVEL_STYLE, pct

PASTEL = ["#C9B8F5", "#F7B2CC", "#A9E5C8", "#9ED3F5", "#FFD9A8", "#F3E19A"]
LVL_COL = {"faible": "#A9E5C8", "modere": "#F5E08F", "eleve": "#F7B58E", "urgent": "#F27791"}


def _dname(slug: str) -> str:
    d = DOMAINES.get(slug)
    return f"{d.icon} {d.title}" if d else slug


def tableau_de_bord() -> None:
    st.title("📊 Tableau de bord")
    s = db.stats()
    c = st.columns(4)
    c[0].metric("À relire", s["nouveaux"])
    c[1].metric("Urgentes à relire", s["urgents"])
    c[2].metric("Consultations partagées", s["total"])
    c[3].metric("Patients", s["patients"])
    if not s["total"]:
        st.markdown('<div class="pill-card">Aucune consultation partagée pour le moment. Elles apparaîtront ici dès qu\'un patient en enverra une.</div>', unsafe_allow_html=True)
        return
    a, b = st.columns(2)
    with a:
        df = pd.DataFrame(s["par_domaine"])
        df["domaine"] = df["domain"].map(_dname)
        fig = px.pie(df, names="domaine", values="n", hole=.55, color_discrete_sequence=PASTEL, title="Répartition par spécialité")
        fig.update_traces(textinfo="value", marker=dict(line=dict(color="#fff", width=3)))
        st.plotly_chart(ui.pastel_fig(fig), width="stretch", key="dash-pie")
    with b:
        df = pd.DataFrame(s["par_niveau"])
        order = ["faible", "modere", "eleve", "urgent"]
        df["lvl"] = pd.Categorical(df["level"], order, ordered=True)
        df = df.sort_values("lvl")
        fig = go.Figure(go.Bar(x=[LEVEL_STYLE[l]["label"] for l in df["level"]], y=df["n"], marker_color=[LVL_COL[l] for l in df["level"]], marker_cornerradius=12))
        fig.update_layout(title="Niveaux de priorité")
        st.plotly_chart(ui.pastel_fig(fig), width="stretch", key="dash-bar")
    if len(s["par_jour"]) > 1:
        df = pd.DataFrame(s["par_jour"])
        fig = px.area(df, x="d", y="n", title="Consultations partagées (30 derniers jours)", color_discrete_sequence=["#C9B8F5"])
        fig.update_xaxes(title=""); fig.update_yaxes(title="", gridcolor="#F0EBFA")
        st.plotly_chart(ui.pastel_fig(fig, 240), width="stretch", key="dash-area")
    st.markdown('<div class="sec">⏳ À relire en priorité</div>', unsafe_allow_html=True)
    q = [r for r in db.shared_consultations("nouveau")][:8]
    if q:
        st.dataframe(pd.DataFrame([{"N°": r["id"], "Priorité": f'{LEVEL_STYLE[r["level"]]["emoji"]} {LEVEL_STYLE[r["level"]]["label"]}', "Patient": r["patient_name"], "Spécialité": _dname(r["domain"]), "Date": fmt_date(r["created_at"])} for r in q]),
                     hide_index=True, width="stretch")
    else:
        st.success("Tout est relu 🎉")


def consultations() -> None:
    st.title("📥 Consultations partagées")
    doc = auth.current_user()
    c1, c2, c3 = st.columns(3)
    stat = c1.selectbox("Statut", ["Tous", "À relire", "Relues"], key="f-stat")
    dom = c2.selectbox("Spécialité", ["Toutes"] + list(DOMAINES), format_func=lambda k: k if k == "Toutes" else _dname(k), key="f-dom")
    lvl = c3.selectbox("Priorité", ["Toutes", "urgent", "eleve", "modere", "faible"], format_func=lambda k: k if k == "Toutes" else LEVEL_STYLE[k]["label"], key="f-lvl")
    rows = db.shared_consultations("nouveau" if stat == "À relire" else None, None if dom == "Toutes" else dom)
    if stat == "Relues":
        rows = [r for r in rows if r["status"] != "nouveau"]
    if lvl != "Toutes":
        rows = [r for r in rows if r["level"] == lvl]
    if not rows:
        st.markdown('<div class="pill-card">Aucune consultation ne correspond à ces filtres.</div>', unsafe_allow_html=True)
        return
    st.dataframe(pd.DataFrame([{"N°": r["id"], "Priorité": f'{LEVEL_STYLE[r["level"]]["emoji"]} {LEVEL_STYLE[r["level"]]["label"]}', "Patient": r["patient_name"], "Spécialité": _dname(r["domain"]),
                                "Score": pct(r["score"]) if r["score"] is not None else "—", "Date": fmt_date(r["created_at"]), "Statut": "⏳ À relire" if r["status"] == "nouveau" else "✅ Relue"} for r in rows]),
                 hide_index=True, width="stretch")
    ids = [r["id"] for r in rows]
    sel = st.selectbox("Ouvrir le dossier", ids, format_func=lambda i: next(f'n°{r["id"]} · {r["patient_name"]} · {_dname(r["domain"])} · {LEVEL_STYLE[r["level"]]["label"]}' for r in rows if r["id"] == i), key="f-open")
    dossier(sel, doc)


def dossier(cid: int, doc: dict) -> None:
    c = db.get_consultation(cid)
    if c is None or not c["shared"]:
        st.warning("Consultation introuvable ou non partagée.")
        return
    d = DOMAINES.get(c["domain"])
    res = Result.from_json(c["result"])
    st.markdown(f'<div class="sec">{d.icon if d else "🩺"} Dossier n°{c["id"]} <small>{escape(c["patient_name"])} · {escape(c["patient_email"])} · {fmt_date(c["created_at"])}</small></div>', unsafe_allow_html=True)
    ui.render_result(res, d, c["answers"], key=f"d{cid}", simulate=False)
    t1, t2 = st.tabs(["🧾 Réponses du patient", "💬 Conversation"])
    with t1:
        st.dataframe(pd.DataFrame(ui.answers_rows(d, c["answers"])), hide_index=True, width="stretch")
    with t2:
        from chat import thread_html
        st.markdown(thread_html(c["transcript"], len(c["transcript"])), unsafe_allow_html=True)
    st.markdown('<div class="sec">📝 Relecture</div>', unsafe_allow_html=True)
    if c["doctor_note"]:
        st.markdown(f'<div class="note-doc">Dernière note de <b>{escape(c.get("doctor_name") or "—")}</b> :<br>{escape(c["doctor_note"])}</div>', unsafe_allow_html=True)
    with st.form(f"review-{cid}", border=False):
        note = st.text_area("Note pour le patient (visible dans son historique)", value=c["doctor_note"], max_chars=1500, key=f"note-{cid}")
        status = st.radio("Statut", ["vu", "suivi"], format_func={"vu": "✅ Relue", "suivi": "📌 À suivre"}.get, horizontal=True, key=f"status-{cid}")
        if st.form_submit_button("Enregistrer la relecture", type="primary"):
            db.review(cid, doc["id"], note, status)
            st.success("Relecture enregistrée.")
            time.sleep(.4)
            st.rerun()


def patients() -> None:
    st.title("🧑‍🤝‍🧑 Patients")
    rows = db.patients_overview()
    if not rows:
        st.markdown('<div class="pill-card">Aucun patient n\'a encore partagé de consultation.</div>', unsafe_allow_html=True)
        return
    st.dataframe(pd.DataFrame([{"Patient": r["name"], "E-mail": r["email"], "Consultations": r["n"], "Dernière": fmt_date(r["last"]),
                                "Priorité max": ["faible", "modere", "eleve", "urgent"][r["worst"]]} for r in rows]), hide_index=True, width="stretch")
    pid = st.selectbox("Voir le suivi de", [r["id"] for r in rows], format_func=lambda i: next(r["name"] for r in rows if r["id"] == i), key="p-sel")
    cs = db.patient_shared(pid)
    scored = [c for c in cs if c["score"] is not None]
    if len(scored) >= 1:
        df = pd.DataFrame([{"date": pd.to_datetime(c["created_at"], unit="s"), "score": c["score"] * 100, "domaine": _dname(c["domain"])} for c in scored])
        fig = px.scatter(df, x="date", y="score", color="domaine", color_discrete_sequence=PASTEL, title="Scores des consultations dans le temps", size_max=14)
        fig.update_traces(marker=dict(size=14, line=dict(color="#fff", width=2)))
        fig.update_yaxes(title="probabilité (%)", range=[0, 100], gridcolor="#F0EBFA"); fig.update_xaxes(title="")
        st.plotly_chart(ui.pastel_fig(fig, 280), width="stretch", key="pat-scatter")
    for c in cs:
        d = DOMAINES.get(c["domain"])
        res = Result.from_json(c["result"])
        with st.expander(f'{_dname(c["domain"])} · {fmt_date(c["created_at"])} · {LEVEL_STYLE[c["level"]]["emoji"]} {res.headline}'):
            st.write(res.summary.replace("**", ""))
            st.caption(f"Priorité {LEVEL_STYLE[c['level']]['label'].lower()} · {'relue' if c['status'] != 'nouveau' else 'à relire'}")
