"""Composants d'affichage partagés : carte de résultat, jauge animée, explicabilité (XAI), simulateur « et si ? »."""
from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import streamlit as st

from core import Result
from style import LEVEL_STYLE, fmt, pct

DISCLAIMER = ("Cette estimation est **indicative** et ne constitue pas un diagnostic. "
              "En cas de doute ou de symptômes qui s'aggravent, consultez un médecin ; en urgence, appelez le **190**.")


def gauge(score: float | None, level: str, label: str) -> str:
    ls = LEVEL_STYLE[level]
    if score is None:
        return f'<div class="gauge"><div class="num" style="color:{ls["fg"]};font-size:3rem">{ls["emoji"]}</div></div>'
    off = 427 * (1 - max(.01, min(.99, score)))
    return (f'<div class="gauge" style="--off:{off:.0f}"><svg width="160" height="160" viewBox="0 0 160 160">'
            f'<circle class="bg" cx="80" cy="80" r="68" fill="none" stroke-width="16"/>'
            f'<circle class="fg" cx="80" cy="80" r="68" fill="none" stroke-width="16" stroke="{ls["ring"]}"/></svg>'
            f'<div class="num" style="color:{ls["fg"]}"><div>{pct(score)}<small>{escape(label)}</small></div></div></div>')


def result_card(res: Result) -> None:
    ls = LEVEL_STYLE[res.level]
    if res.urgent:
        st.markdown(f'<div class="urgent-banner">🚨 <strong>Appelez le 190 (SAMU)</strong> si la situation est actuelle ou s\'aggrave. {fmt(res.summary) if res.score is None else ""}</div>', unsafe_allow_html=True)
    demo = ""
    summary = "" if (res.urgent and res.score is None) else f"<p>{fmt(res.summary)}</p>"
    orient = f'<span class="chip" style="margin-left:.4rem">🧭 {escape(res.orientation)}</span>' if res.orientation and res.orientation != "—" else ""
    st.markdown(
        f'<div class="res-card" style="background:linear-gradient(135deg,{ls["bg"]},#fff 130%)">{gauge(res.score, res.level, res.score_label.split(" ")[0] if res.score is not None else "")}'
        f'<div><span class="chip" style="color:{ls["fg"]}">{ls["emoji"]} Priorité {ls["label"].lower()}</span>{orient}{demo}'
        f'<h2>{escape(res.headline)}</h2>{summary}</div></div>', unsafe_allow_html=True)
    if res.score is not None:
        st.caption(res.score_label)


def top_bars(res: Result) -> None:
    if len(res.top) < 2:
        return
    st.markdown('<div class="sec">🔎 Autres pistes <small>classées par probabilité</small></div>', unsafe_allow_html=True)
    rows = "".join(f'<div class="hb"><div class="t"><span>{escape(n)}</span><span>{pct(p)}</span></div><div class="tr"><div class="f" style="--w:{max(2, p*100):.0f}%"></div></div></div>' for n, p in res.top)
    st.markdown(f'<div class="pill-card">{rows}</div>', unsafe_allow_html=True)


def xai_block(res: Result, key: str = "x") -> None:
    ex = res.explain
    if not ex or not ex.get("items"):
        return
    items = [i for i in ex["items"] if abs(i["delta"]) >= 0.005][:8]
    st.markdown('<div class="sec">🧠 Pourquoi ce résultat ? <small>ce qui a pesé dans l’analyse</small></div>', unsafe_allow_html=True)
    base, final = ex["base"], ex["final"]
    st.markdown(f"L'analyse part d'un **profil de référence** (≈ {pct(base)}), puis chaque réponse fait **monter** ou **descendre** la probabilité jusqu'à **{pct(final)}**. "
                "Plus la barre est longue, plus la réponse a pesé.")
    if not items:
        st.info("Aucune réponse n'a pesé de façon notable : le profil est proche de la référence.")
        return
    mx = max(abs(i["delta"]) for i in items)
    rows = []
    for i in items:
        w = max(3, abs(i["delta"]) / mx * 48)
        cls = "up" if i["delta"] > 0 else "down"
        rows.append(f'<div class="xrow"><div class="lab"><b>{escape(i["label"])}</b><span>{escape(i["value_text"])}</span></div>'
                    f'<div class="xtrack"><div class="xbar {cls}" style="--w:{w:.0f}%"></div></div>'
                    f'<div class="xval {cls}">{i["delta"]*100:+.0f} pts</div></div>')
    st.markdown('<div class="legend"><span><i style="background:#F27791"></i>augmente la probabilité</span><span><i style="background:#6BCB9B"></i>la diminue</span></div>'
                f'<div class="pill-card">{"".join(rows)}</div>', unsafe_allow_html=True)
    with st.expander("Voir la cascade détaillée"):
        labels = ["Référence"] + [i["label"] for i in items] + (["Autres réponses"] if len(ex["items"]) > len(items) else []) + ["Résultat"]
        rest = final - base - sum(i["delta"] for i in items)
        ys = [base * 100] + [i["delta"] * 100 for i in items] + ([rest * 100] if len(ex["items"]) > len(items) else []) + [final * 100]
        meas = ["absolute"] + ["relative"] * (len(ys) - 2) + ["total"]
        fig = go.Figure(go.Waterfall(x=labels, y=ys, measure=meas, increasing=dict(marker=dict(color="#F7A5BC")), decreasing=dict(marker=dict(color="#8EDDB5")),
                                     totals=dict(marker=dict(color="#C9B8F5")), connector=dict(line=dict(color="#D9D0F2")), text=[f"{y:+.0f}" if m == "relative" else f"{y:.0f} %" for y, m in zip(ys, meas)], textposition="outside"))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Nunito", color="#3B3558"),
                          yaxis=dict(title="probabilité (%)", gridcolor="#F0EBFA"), showlegend=False)
        st.plotly_chart(fig, width="stretch", key=f"wf-{key}")
        st.caption("La somme des contributions correspond exactement à l'écart entre la référence et le résultat.")


def advice_block(res: Result) -> None:
    if not res.advice:
        return
    st.markdown('<div class="sec">💡 Les conseils de Pulse</div>', unsafe_allow_html=True)
    st.markdown("".join(f'<div class="pill-card adv"><div class="ic">✓</div><div>{fmt(a)}</div></div>' for a in res.advice), unsafe_allow_html=True)


def whatif_block(res: Result) -> None:
    if not res.whatif:
        return
    st.markdown('<div class="sec">🔮 Et si… ? <small>ce qui ferait baisser le risque</small></div>', unsafe_allow_html=True)
    st.markdown("".join(f'<div class="pill-card">Si <b>{escape(w["label"])}</b> passait de <b>{escape(w["from"])}</b> à <b>{escape(w["to"])}</b> : '
                        f'<span class="xval down">{w["delta"]*100:+.0f} pts</span></div>' for w in res.whatif), unsafe_allow_html=True)


def simulator(domain, answers: dict, p_now: float) -> None:
    """Curseurs interactifs sur les facteurs modifiables : recalcule la probabilité en direct."""
    qm = domain.qmap()
    feats = domain.answered_features(answers)
    mods = [m for m in domain.modifiable if m["key"] in feats and qm[m["key"]].kind in ("number", "yesno")]
    if not mods:
        return
    with st.expander("🎛️ Simulateur : et si je changeais… ?"):
        new = dict(answers)
        for m in mods:
            q, cur = qm[m["key"]], feats[m["key"]]
            k = f"sim-{domain.slug}-{m['key']}"
            if q.kind == "number":
                step = q.step or 1
                val = st.slider(f"{m['label']} ({q.unit})".replace(" ()", ""), float(q.min), float(q.max), float(cur), float(step), key=k)
            else:
                val = st.radio(m["label"], ["oui", "non"], index=0 if cur == "oui" else 1, horizontal=True, key=k, format_func=lambda v: "Oui" if v == "oui" else "Non")
            new[m["key"]] = val
        p_new = domain.score(new)
        d = (p_new - p_now) * 100
        c1, c2, c3 = st.columns(3)
        c1.metric("Avant", pct(p_now))
        c2.metric("Avec vos changements", pct(p_new), f"{d:+.0f} pts", delta_color="inverse")
        c3.metric("Écart", f"{abs(d):.0f} pts", "plus bas" if d < -0.5 else ("plus haut" if d > 0.5 else "inchangé"), delta_color="off")
        st.caption("Simulation indicative : elle ne garantit pas l'effet d'un changement réel.")


def render_result(res: Result, domain=None, answers: dict | None = None, key: str = "r", simulate: bool = True, after_card=None) -> None:
    result_card(res)
    if after_card is not None:
        after_card()
    top_bars(res)
    xai_block(res, key)
    whatif_block(res)
    if simulate and domain is not None and answers and res.score is not None and not res.urgent:
        simulator(domain, answers, res.score)
    advice_block(res)
    st.markdown(f'<div class="disclaimer">ℹ️ {fmt(DISCLAIMER)}</div>', unsafe_allow_html=True)


def answers_rows(domain, answers: dict) -> list[dict]:
    """Réponses du patient sous forme de lignes lisibles (pour le dossier médecin / l'historique)."""
    from domaines.symptomes_fr import SYMPTOMES

    qm = domain.qmap()
    rows = []
    for k, v in answers.items():
        if k == "_stop":
            continue
        if k == "_symptomes":
            rows.append({"Question": "Symptômes déclarés", "Réponse": ", ".join(SYMPTOMES.get(x, x) for x in v)})
        elif k.startswith("s:"):
            rows.append({"Question": SYMPTOMES.get(k[2:], k[2:]), "Réponse": {"oui": "Oui", "non": "Non"}.get(v, "Ne sait pas")})
        elif k in qm:
            q = qm[k]
            rows.append({"Question": q.short or q.key.strip("_").capitalize(), "Réponse": q.label_for(v)})
    return rows


def pastel_fig(fig, height: int = 300):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Nunito", color="#3B3558"), legend=dict(orientation="h", y=-0.15))
    return fig
