"""Le chatbot « Pulse » : une conversation par domaine médical.

Moteur : `Domain.next_question(answers)` choisit la prochaine question (liste fixe, questions conditionnelles, ou dialogue
adaptatif pour la médecine générale). Cette page affiche la conversation, recueille la réponse (boutons, curseur, liste),
puis présente le résultat expliqué et propose de l'enregistrer / le partager avec l'équipe médicale.
"""
from __future__ import annotations

import os
import time
from html import escape

import streamlit as st

import auth
import db
import ui
from domaines.base import Domain, Question
from style import ECG_SVG, fmt

TYPING_S = float(os.environ.get("PULSE_TYPING_S", 0.55))  # durée du « Pulse écrit… » (0 dans les tests)


# ----------------------------------------------------------------------------- état
def new_state(dom: Domain) -> dict:
    return {"answers": {}, "log": [{"who": "pulse", "text": t} for t in dom.intro], "stack": [], "result": None, "saved": None,
            "shown": None, "n": 0, "new_from": 0}


def state(dom: Domain) -> dict:
    k = f"chat:{dom.slug}"
    if k not in st.session_state:
        st.session_state[k] = new_state(dom)
    return st.session_state[k]


def reset(dom: Domain) -> None:
    st.session_state[f"chat:{dom.slug}"] = new_state(dom)


def commit(dom: Domain, S: dict, q: Question, value, label: str, extra: tuple = (), stop: bool = False) -> None:
    keys = [q.key, *extra]
    S["new_from"] = len(S["log"])
    S["stack"].append({"keys": keys + (["_stop"] if stop else []), "log_len": len(S["log"])})
    S["log"].append({"who": "me", "text": label})
    S["answers"][q.key] = value
    for k in extra:
        S["answers"][k] = None
    if stop:
        S["answers"]["_stop"] = "oui"
    S["n"] += 1
    st.rerun()


def undo(S: dict) -> None:
    if not S["stack"]:
        return
    e = S["stack"].pop()
    for k in e["keys"]:
        S["answers"].pop(k, None)
    S["log"] = S["log"][: e["log_len"]]
    S["result"], S["saved"] = None, None
    S["shown"] = e["keys"][0]
    S["new_from"] = len(S["log"])
    S["n"] += 1


# ----------------------------------------------------------------------------- rendu de la conversation
def thread_html(log: list[dict], new_from: int, typing: bool = False) -> str:
    out = []
    for i, m in enumerate(log):
        me = m["who"] == "me"
        cls = "new" if i >= new_from else ""
        delay = f' style="animation-delay:{(i - new_from) * 0.12:.2f}s"' if i >= new_from else ""
        hint = f'<span class="hint">{escape(m["hint"])}</span>' if m.get("hint") else ""
        out.append(f'<div class="row {"me" if me else ""}"><div class="av {"me" if me else "pulse"}">{"🙂" if me else "💗"}</div>'
                   f'<div class="bubble {"me" if me else "pulse"} {cls}"{delay}>{fmt(m["text"])}{hint}</div></div>')
    if typing:
        out.append('<div class="row"><div class="av pulse">💗</div><div class="bubble pulse new"><span class="dots"><i></i><i></i><i></i></span></div></div>')
    return f'<div class="thread">{"".join(out)}</div>'


def header(dom: Domain, progress: float) -> None:
    demo = ""
    st.markdown(f'<div class="chat-head" style="background:linear-gradient(120deg,{dom.color},#fff 150%)"><div class="em">{dom.icon}</div>'
                f'<div style="flex:1"><h2>{escape(dom.title)}{demo}</h2><div class="sub">{escape(dom.tagline)}</div>'
                f'<div class="pbar"><span style="width:{max(4, progress*100):.0f}%"></span></div></div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- saisie des réponses
def composer(dom: Domain, S: dict, q: Question) -> None:
    n, slug = S["n"], dom.slug
    group_rest = ()
    if q.group:
        group_rest = tuple(x.key for x in dom.visible(S["answers"]) if x.group == q.group and x.key != q.key and x.key not in S["answers"])
    with st.container(key="composer"):
        st.markdown('<div class="composer-label">Votre réponse</div>', unsafe_allow_html=True)
        if q.kind == "yesno":
            cols = st.columns(2 + int(q.skippable))
            if cols[0].button("✅  Oui", key=f"{slug}-{n}-oui", width="stretch"):
                commit(dom, S, q, "oui", "Oui")
            if cols[1].button("❌  Non", key=f"{slug}-{n}-non", width="stretch"):
                commit(dom, S, q, "non", "Non")
            if q.skippable and cols[2].button("🤷  " + q.skip_label, key=f"{slug}-{n}-skip", width="stretch"):
                commit(dom, S, q, None, q.skip_label)
        elif q.kind == "choice":
            if len(q.options) <= 8:
                for r in range(0, len(q.options), 2):
                    cols = st.columns(2)
                    for c, (v, lab) in zip(cols, q.options[r:r + 2]):
                        if c.button(lab, key=f"{slug}-{n}-c{r}-{v}", width="stretch"):
                            commit(dom, S, q, v, lab)
            else:
                with st.form(f"form-{slug}-{n}", border=False):
                    lab = st.selectbox("Choisissez", [l for _, l in q.options], key=f"sel-{slug}-{n}", label_visibility="collapsed")
                    if st.form_submit_button("Valider ✓", type="primary"):
                        v = next(v for v, l in q.options if l == lab)
                        commit(dom, S, q, v, lab)
            if q.skippable:
                if st.button("🤷  " + q.skip_label, key=f"{slug}-{n}-skip", width="stretch"):
                    commit(dom, S, q, None, q.skip_label)
        elif q.kind == "number":
            isint = q.decimals == 0 and (q.step is None or float(q.step).is_integer())
            lo, hi = (int(q.min), int(q.max)) if isint else (float(q.min), float(q.max))
            default = q.default if q.default is not None else (lo + hi) / 2
            default = int(default) if isint else float(default)
            step = int(q.step or 1) if isint else float(q.step or 0.1)
            with st.form(f"form-{slug}-{n}", border=False):
                v = st.slider(q.unit or "Valeur", lo, hi, default, step, format="%d" if isint else f"%.{q.decimals}f", key=f"sl-{slug}-{n}", label_visibility="visible" if q.unit else "collapsed")
                c = st.columns(3 if group_rest else (2 if q.skippable else 1))
                ok = c[0].form_submit_button("Valider ✓", type="primary", width="stretch")
                skip = q.skippable and c[1].form_submit_button("🤷 " + q.skip_label, width="stretch")
                skip_all = bool(group_rest) and c[2].form_submit_button("⏭ " + q.group_label, width="stretch")
            if ok:
                commit(dom, S, q, v, q.label_for(v))
            if skip:
                commit(dom, S, q, None, q.skip_label)
            if skip_all:
                commit(dom, S, q, None, q.group_label, extra=group_rest)
        elif q.kind == "multi":
            labels = dict(q.options)
            with st.form(f"form-{slug}-{n}", border=False):
                sel = st.multiselect("Symptômes", [k for k, _ in q.options], format_func=lambda k: labels[k], key=f"ms-{slug}-{n}", placeholder="Tapez pour chercher un symptôme…", label_visibility="collapsed")
                if st.form_submit_button("Valider ✓", type="primary"):
                    if not sel:
                        st.warning("Choisissez au moins un symptôme.")
                    else:
                        commit(dom, S, q, sel, "Mes symptômes : " + ", ".join(labels[k].lower() for k in sel))
        if q.can_finish and st.button("🏁  " + q.finish_label, key=f"{slug}-{n}-finish", width="stretch"):
            commit(dom, S, q, None, q.finish_label, stop=True)
    c1, c2, _ = st.columns([1, 1, 2])
    if S["stack"] and c1.button("↩ Corriger ma dernière réponse", key=f"undo-{slug}-{n}", type="tertiary"):
        undo(S)
        st.rerun()
    if c2.button("↻ Recommencer", key=f"reset-{slug}-{n}", type="tertiary"):
        reset(dom)
        st.rerun()


# ----------------------------------------------------------------------------- enregistrement
def save_box(dom: Domain, S: dict, res) -> None:
    user = auth.current_user()
    if S["saved"] is not None:
        if S["saved"]["shared"]:
            st.success("📨 Consultation enregistrée et **partagée** : un médecin de l'équipe pourra la relire." + (" Les cas urgents sont en tête de file." if res.level == "urgent" else ""))
        else:
            st.info("🔒 Consultation enregistrée **pour vous seul(e)**. Vous pourrez la partager plus tard depuis votre historique.")
        st.caption("Retrouvez-la à tout moment dans « Mon historique » (menu de gauche).")
        if st.button("➕ Nouvelle consultation", key=f"new-{dom.slug}", type="primary"):
            reset(dom)
            st.rerun()
        return
    st.markdown('<div class="sec">📁 Que souhaitez-vous faire de ce résultat ?</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    def save(shared: bool):
        log = [{"who": m["who"], "text": m["text"]} for m in S["log"]]
        cid = db.save_consultation(user["id"], dom.slug, S["answers"], log, res.to_json(), res.level, res.score, shared)
        S["saved"] = {"id": cid, "shared": shared}
        st.rerun()

    if c1.button("📨  Envoyer à un médecin", key=f"share-{dom.slug}", type="primary", width="stretch"):
        save(True)
    if c2.button("🔒  Garder pour moi", key=f"keep-{dom.slug}", width="stretch"):
        save(False)
    st.caption("Un médecin ne voit votre consultation que si vous choisissez de l'envoyer. Vous pouvez la partager ou la supprimer plus tard.")


# ----------------------------------------------------------------------------- page
def render(dom: Domain) -> None:
    S = state(dom)
    answers = S["answers"]
    q = None
    if S["result"] is None:
        q = None if dom.red_flag(answers) else dom.next_question(answers)

    header(dom, 1.0 if (S["result"] is not None or (q is None and answers)) else dom.progress(answers))

    # ---- conversation en cours -------------------------------------------------
    if S["result"] is None:
        ph = st.empty()
        if q is not None and S["shown"] != q.key:
            ph.markdown(thread_html(S["log"], S["new_from"], typing=True), unsafe_allow_html=True)
            time.sleep(TYPING_S)
            S["log"].append({"who": "pulse", "text": q.text, "hint": q.hint})
            S["shown"] = q.key
        ph.markdown(thread_html(S["log"], S["new_from"]), unsafe_allow_html=True)
        S["new_from"] = len(S["log"])
        if q is not None:
            composer(dom, S, q)
            return
        # plus de question : analyse
        S["log"].append({"who": "pulse", "text": "Merci, j'ai tout ce qu'il me faut. Je regarde ça de près…"})
        ph.markdown(thread_html(S["log"], len(S["log"]) - 1), unsafe_allow_html=True)
        box = st.empty()
        box.markdown(f'<div class="analyse">{ECG_SVG}<p>Pulse analyse vos réponses…</p></div>', unsafe_allow_html=True)
        time.sleep(1.1)
        res = dom.result(answers)
        S["log"].append({"who": "pulse", "text": "Voici ce que j'ai trouvé 👇"})
        S["result"] = res
        box.empty()
        st.rerun()
        return

    # ---- résultat --------------------------------------------------------------
    res = S["result"]
    with st.expander("💬 Revoir la conversation"):
        st.markdown(thread_html(S["log"], len(S["log"])), unsafe_allow_html=True)
    ui.render_result(res, dom, answers, key=f"{dom.slug}-{S['n']}", after_card=lambda: save_box(dom, S, res))
    if S["saved"] is None:
        c1, _ = st.columns([1, 3])
        if c1.button("↩ Corriger ma dernière réponse", key=f"undo-res-{dom.slug}", type="tertiary"):
            undo(S)
            st.rerun()
