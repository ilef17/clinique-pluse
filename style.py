"""Habillage global : thème pastel, animations douces, bulles de discussion.

Les couleurs de la page viennent de .streamlit/config.toml ; ce fichier ajoute ce que Streamlit ne sait pas thémer
(bulles, cartes, jauge animée, écran de connexion). Toutes les animations respectent `prefers-reduced-motion`.
"""
from __future__ import annotations

import re
from html import escape

import streamlit as st

# Palette pastel
INK, MUTED = "#3B3558", "#7A7596"
LEVEL_STYLE = {
    "faible": dict(bg="#D8F5E6", fg="#2F8F63", ring="#7ED9A8", label="Faible", emoji="🌿"),
    "modere": dict(bg="#FFF1C9", fg="#A57A12", ring="#F5CF6B", label="Modéré", emoji="🌤️"),
    "eleve": dict(bg="#FFDCC8", fg="#BF5A22", ring="#F7A072", label="Élevé", emoji="🔶"),
    "urgent": dict(bg="#FFCFD8", fg="#C2264B", ring="#F27791", label="Urgent", emoji="🚨"),
}

CSS = """
<style>
:root {
  --ink: #3B3558; --muted: #7A7596; --card: rgba(255,255,255,.86); --rule: #ECE6FA;
  --lav: #E6DCFF; --rose: #FFD9E6; --mint: #D3F4E6; --sky: #D5ECFF; --peach: #FFE4D1; --butter: #FFF3C8;
  --accent: #8E7CC3; --shadow: 0 8px 28px rgba(142,124,195,.14); --shadow-s: 0 2px 10px rgba(142,124,195,.12);
}
/* ---------- fond + bulles flottantes ---------- */
.stApp { background: linear-gradient(160deg, #FFF8FC 0%, #F6F2FF 45%, #EEF8FF 100%) fixed; color: var(--ink); }
.bg-blobs { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.bg-blobs i { position: absolute; border-radius: 50%; filter: blur(46px); opacity: .55; animation: float 18s ease-in-out infinite; }
.bg-blobs i:nth-child(1) { width: 340px; height: 340px; background: var(--rose);  left: -80px;  top: 8%;  }
.bg-blobs i:nth-child(2) { width: 420px; height: 420px; background: var(--lav);   right: -120px; top: -60px; animation-delay: -4s; }
.bg-blobs i:nth-child(3) { width: 300px; height: 300px; background: var(--mint);  left: 38%;  bottom: -90px; animation-delay: -8s; }
.bg-blobs i:nth-child(4) { width: 240px; height: 240px; background: var(--butter);right: 12%;  bottom: 14%; animation-delay: -12s; }
@keyframes float { 0%,100% { transform: translate(0,0) scale(1); } 33% { transform: translate(30px,-26px) scale(1.06); } 66% { transform: translate(-22px,22px) scale(.96); } }
[data-testid="stMainBlockContainer"] { position: relative; z-index: 1; max-width: 1180px; padding: 1.6rem 2rem 3.5rem; }
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.stApp h1, .stApp h2, .stApp h3 { color: var(--ink); letter-spacing: -.01em; font-weight: 700; }
.stApp h1 { font-size: 1.9rem; }
.stApp p, .stApp label, .stApp li { color: var(--ink); }

/* ---------- barre latérale ---------- */
[data-testid="stSidebar"] { z-index: 3; background: linear-gradient(180deg, #FFFFFFcc, #F4EEFFcc); backdrop-filter: blur(8px); border-right: 1px solid var(--rule); }
[data-testid="stSidebarNav"] a { border-radius: 14px; transition: transform .18s ease, background .18s ease; }
[data-testid="stSidebarNav"] a:hover { transform: translateX(4px); background: var(--lav); }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: linear-gradient(90deg, var(--lav), var(--rose)); font-weight: 700; }
.user-chip { display: flex; gap: .7rem; align-items: center; padding: .7rem .8rem; background: var(--card); border: 1px solid var(--rule); border-radius: 16px; box-shadow: var(--shadow-s); margin-bottom: .6rem; }
.user-avatar { width: 38px; height: 38px; border-radius: 50%; display: grid; place-items: center; font-weight: 800; color: #fff; background: linear-gradient(135deg, #B9A6F0, #F4A6C3); flex: none; }
.user-name { font-weight: 700; font-size: .92rem; line-height: 1.15; } .user-mail { font-size: .74rem; color: var(--muted); word-break: break-all; }
.role-tag { display: inline-block; font-size: .68rem; font-weight: 700; padding: .08rem .5rem; border-radius: 999px; background: var(--mint); color: #2F8F63; margin-top: .15rem; }
.role-tag.doc { background: var(--sky); color: #3B78B5; }

/* ---------- boutons ---------- */
.stButton > button, [data-testid="stFormSubmitButton"] button, [data-testid="stPageLink"] a {
  border-radius: 16px; border: 1.5px solid var(--rule); background: #fff; color: var(--ink); font-weight: 600;
  transition: transform .15s ease, box-shadow .15s ease, background .15s ease, border-color .15s ease; box-shadow: var(--shadow-s); }
.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover, [data-testid="stPageLink"] a:hover {
  transform: translateY(-2px); box-shadow: 0 8px 18px rgba(142,124,195,.22); border-color: var(--accent); background: #FBF8FF; }
.stButton > button:active { transform: translateY(0) scale(.98); }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {
  background: linear-gradient(135deg, #B9A6F0, #F4A6C3); color: #fff; border: 0; text-shadow: 0 1px 0 rgba(0,0,0,.08); }
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover { background: linear-gradient(135deg, #A893EA, #F095B8); color: #fff; }
.stButton > button[kind="tertiary"] { box-shadow: none; border: 0; background: transparent; color: var(--muted); font-weight: 500; }
.stButton > button[kind="tertiary"]:hover { color: var(--accent); background: transparent; box-shadow: none; transform: none; }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] { border-radius: 14px !important; }
[data-testid="stForm"] { background: var(--card); border: 1px solid var(--rule); border-radius: 26px; box-shadow: var(--shadow-s); padding: 1.8rem 2rem 2rem !important; overflow: visible; }
[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--rule); border-radius: 20px; padding: .9rem 1.1rem; box-shadow: var(--shadow-s); }
[data-testid="stExpander"] { border: 1px solid var(--rule); border-radius: 18px; background: var(--card); }
[data-testid="stDataFrame"] { border-radius: 16px; overflow: hidden; border: 1px solid var(--rule); }

/* ---------- héros d'accueil ---------- */
.hero { position: relative; overflow: hidden; border-radius: 30px; padding: 2.2rem 2.4rem; margin-bottom: 1.6rem;
  background: linear-gradient(120deg, #F3E9FF 0%, #FFE6F0 55%, #E3F4FF 100%); box-shadow: var(--shadow); border: 1px solid #fff; animation: fadeUp .7s ease both; }
.hero h1 { font-size: 2.2rem; margin: 0 0 .35rem; background: linear-gradient(90deg, #7F69C6, #E0669A, #4F9FD6, #7F69C6); background-size: 300% 100%; -webkit-background-clip: text; background-clip: text; color: transparent; animation: shimmer 9s linear infinite; }
.hero p { max-width: 58ch; font-size: 1.02rem; color: #5A5478; margin: 0; }
.hero .ecg { position: absolute; left: 0; right: 0; bottom: 14px; width: 100%; height: 56px; opacity: .55; }
.hero .pulse { position: absolute; right: 2.2rem; top: 1.4rem; font-size: 4.2rem; animation: bob 4s ease-in-out infinite; filter: drop-shadow(0 8px 12px rgba(224,102,154,.3)); }
@keyframes shimmer { to { background-position: -300% 0; } }
@keyframes bob { 0%,100% { transform: translateY(0) rotate(-4deg); } 50% { transform: translateY(-10px) rotate(4deg); } }
.ecg-line { fill: none; stroke: #E0669A; stroke-width: 2.4; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 520; stroke-dashoffset: 520; animation: draw 3.6s ease-in-out infinite; }
@keyframes draw { 0% { stroke-dashoffset: 520; } 55%,100% { stroke-dashoffset: 0; } }
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes pop { 0% { opacity: 0; transform: scale(.85) translateY(8px); } 70% { transform: scale(1.03); } 100% { opacity: 1; transform: none; } }

/* ---------- cartes de domaines ---------- */
.dom-card { position: relative; border-radius: 26px; padding: 1.25rem 1.3rem 1.1rem; min-height: 190px; border: 1.5px solid #fff; box-shadow: var(--shadow-s);
  transition: transform .25s cubic-bezier(.2,.8,.2,1), box-shadow .25s ease; animation: fadeUp .6s ease both; overflow: hidden; }
.dom-card:hover { transform: translateY(-6px) rotate(-.4deg); box-shadow: 0 16px 34px rgba(142,124,195,.26); }
.dom-card .em { font-size: 2.3rem; display: inline-block; transition: transform .3s ease; } .dom-card:hover .em { transform: scale(1.18) rotate(-8deg); }
.dom-card h3 { margin: .25rem 0 .1rem; font-size: 1.15rem; } .dom-card .tag { color: #5F5A7C; font-size: .88rem; margin-bottom: .55rem; }
.dom-card .mod { font-size: .74rem; font-weight: 600; padding: .15rem .6rem; border-radius: 999px; background: rgba(255,255,255,.7); display: inline-block; }
.dom-card::after { content: ""; position: absolute; width: 130px; height: 130px; border-radius: 50%; right: -40px; bottom: -50px; background: rgba(255,255,255,.45); }
.demo-badge { display: inline-block; font-size: .68rem; font-weight: 800; letter-spacing: .04em; padding: .1rem .5rem; border-radius: 999px; background: #FFF1C9; color: #A57A12; margin-left: .35rem; vertical-align: middle; }

/* ---------- discussion ---------- */
.chat-head { display: flex; align-items: center; gap: 1rem; padding: 1rem 1.3rem; border-radius: 26px; margin-bottom: .9rem; box-shadow: var(--shadow-s); border: 1.5px solid #fff; animation: fadeUp .5s ease both; }
.chat-head .em { font-size: 2.2rem; } .chat-head h2 { margin: 0; font-size: 1.3rem; } .chat-head .sub { color: #5F5A7C; font-size: .86rem; }
.pbar { height: 9px; background: rgba(255,255,255,.7); border-radius: 99px; overflow: hidden; margin-top: .4rem; }
.pbar > span { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, #B9A6F0, #F4A6C3); transition: width .6s ease; }
.thread { display: flex; flex-direction: column; gap: .7rem; padding: .4rem .1rem 1rem; }
.row { display: flex; gap: .6rem; align-items: flex-end; max-width: 100%; }
.row.me { flex-direction: row-reverse; }
.av { width: 38px; height: 38px; border-radius: 50%; display: grid; place-items: center; font-size: 1.15rem; flex: none; box-shadow: var(--shadow-s); }
.av.pulse { background: linear-gradient(135deg, #FFD9E6, #E6DCFF); } .av.me { background: linear-gradient(135deg, #D5ECFF, #D3F4E6); }
.bubble { padding: .75rem 1.05rem; border-radius: 20px; max-width: min(640px, 82%); line-height: 1.5; font-size: .97rem; box-shadow: var(--shadow-s); }
.bubble.pulse { background: #fff; border: 1.5px solid var(--rule); border-bottom-left-radius: 6px; }
.bubble.me { background: linear-gradient(135deg, #CBB8F7, #F7B2CC); color: #fff; border-bottom-right-radius: 6px; font-weight: 600; text-shadow: 0 1px 0 rgba(0,0,0,.08); }
.bubble .hint { display: block; margin-top: .35rem; font-size: .8rem; color: var(--muted); }
.bubble.new { animation: pop .45s cubic-bezier(.2,.9,.3,1.2) both; }
.dots { display: inline-flex; gap: 5px; padding: .35rem .1rem; } .dots i { width: 8px; height: 8px; border-radius: 50%; background: #B9A6F0; animation: bounce 1s infinite; }
.dots i:nth-child(2) { animation-delay: .15s; background: #F4A6C3; } .dots i:nth-child(3) { animation-delay: .3s; background: #8FD0F0; }
@keyframes bounce { 0%,60%,100% { transform: translateY(0); opacity: .5; } 30% { transform: translateY(-7px); opacity: 1; } }
.st-key-composer { background: var(--card); border: 1.5px solid var(--rule); border-radius: 24px; padding: 1rem 1.1rem 1.1rem; box-shadow: var(--shadow); animation: fadeUp .4s ease both; }
.composer-label { font-size: .78rem; color: var(--muted); font-weight: 600; margin: 0 0 .5rem; text-transform: uppercase; letter-spacing: .06em; }
.analyse { text-align: center; padding: 1.6rem 1rem; } .analyse .ecg { width: min(420px, 90%); height: 70px; } .analyse p { color: var(--muted); font-weight: 600; margin-top: .2rem; }

/* ---------- résultat ---------- */
.res-card { border-radius: 30px; padding: 1.6rem 1.8rem; box-shadow: var(--shadow); border: 2px solid #fff; display: grid; grid-template-columns: 170px 1fr; gap: 1.6rem; align-items: center; animation: pop .6s ease both; }
@media (max-width: 720px) { .res-card { grid-template-columns: 1fr; text-align: center; } }
.gauge { position: relative; width: 160px; height: 160px; margin: auto; }
.gauge svg { transform: rotate(-90deg); } .gauge .bg { stroke: rgba(255,255,255,.75); } .gauge .fg { stroke-linecap: round; stroke-dasharray: 427; stroke-dashoffset: 427; animation: gfill 1.4s .2s cubic-bezier(.3,.8,.3,1) forwards; }
@keyframes gfill { to { stroke-dashoffset: var(--off); } }
.gauge .num { position: absolute; inset: 0; display: grid; place-items: center; text-align: center; font-weight: 800; font-size: 2rem; line-height: 1; }
.gauge .num small { display: block; font-size: .66rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase; opacity: .7; margin-top: .2rem; }
.chip { display: inline-flex; align-items: center; gap: .35rem; padding: .22rem .8rem; border-radius: 999px; font-weight: 800; font-size: .8rem; background: rgba(255,255,255,.75); }
.res-card h2 { margin: .5rem 0 .3rem; font-size: 1.45rem; } .res-card p { margin: 0; line-height: 1.55; }
.urgent-banner { border-radius: 24px; padding: 1.1rem 1.4rem; background: linear-gradient(120deg, #FFD0D9, #FFE2C8); border: 2px solid #fff; box-shadow: 0 0 0 0 rgba(242,119,145,.5); animation: pulse 1.8s infinite; margin-bottom: 1rem; font-size: 1.02rem; }
@keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(242,119,145,.5); } 70% { box-shadow: 0 0 0 18px rgba(242,119,145,0); } 100% { box-shadow: 0 0 0 0 rgba(242,119,145,0); } }
.sec { margin: 1.4rem 0 .5rem; font-weight: 800; font-size: 1.08rem; display: flex; align-items: center; gap: .5rem; }
.sec small { font-weight: 500; color: var(--muted); font-size: .82rem; }
.pill-card { background: var(--card); border: 1.5px solid var(--rule); border-radius: 18px; padding: .75rem 1rem; margin-bottom: .5rem; box-shadow: var(--shadow-s); animation: fadeUp .5s ease both; }
.adv { display: flex; gap: .7rem; align-items: flex-start; } .adv .ic { flex: none; width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; background: var(--mint); font-size: .85rem; }
.disclaimer { font-size: .8rem; color: var(--muted); background: rgba(255,255,255,.6); border-radius: 16px; padding: .7rem 1rem; margin-top: 1rem; border: 1px dashed #D9D0F2; }
/* XAI */
.xai-head { display: flex; justify-content: space-between; font-size: .8rem; color: var(--muted); margin-bottom: .3rem; font-weight: 600; }
.xrow { display: grid; grid-template-columns: minmax(130px, 34%) 1fr 62px; gap: .6rem; align-items: center; margin: .32rem 0; font-size: .9rem; }
.xrow .lab b { display: block; font-size: .88rem; } .xrow .lab span { font-size: .74rem; color: var(--muted); }
.xtrack { position: relative; height: 16px; background: #F4F0FC; border-radius: 99px; }
.xtrack::before { content: ""; position: absolute; left: 50%; top: -3px; bottom: -3px; width: 2px; background: #D9D0F2; }
.xbar { position: absolute; top: 0; height: 100%; border-radius: 99px; width: 0; animation: grow .9s cubic-bezier(.3,.8,.3,1) forwards; }
.xbar.up { left: 50%; background: linear-gradient(90deg, #F7B2CC, #F27791); transform-origin: left; }
.xbar.down { right: 50%; background: linear-gradient(270deg, #A9E5C8, #6BCB9B); transform-origin: right; }
@keyframes grow { to { width: var(--w); } }
.xval { font-weight: 800; text-align: right; } .xval.up { color: #C2264B; } .xval.down { color: #2F8F63; }
.legend { display: flex; gap: 1.2rem; font-size: .76rem; color: var(--muted); margin: .2rem 0 .6rem; } .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: .3rem; }
/* barres horizontales simples */
.hb { margin: .35rem 0; } .hb .t { display: flex; justify-content: space-between; font-size: .9rem; font-weight: 600; } .hb .tr { height: 12px; background: #F4F0FC; border-radius: 99px; overflow: hidden; margin-top: .2rem; }
.hb .f { height: 100%; width: 0; border-radius: 99px; background: linear-gradient(90deg, #B9A6F0, #F4A6C3); animation: grow 1s cubic-bezier(.3,.8,.3,1) forwards; }
/* cartes historique */
.hist { display: flex; gap: 1rem; align-items: center; } .hist .em { font-size: 1.8rem; } .hist .meta { color: var(--muted); font-size: .8rem; }
.status { font-size: .72rem; font-weight: 800; padding: .12rem .6rem; border-radius: 999px; }
.status.nouveau { background: var(--butter); color: #A57A12; } .status.vu { background: var(--mint); color: #2F8F63; } .status.prive { background: #EEE9FA; color: #6F65A0; }
.note-doc { background: #F1FAFF; border-left: 4px solid #8FD0F0; border-radius: 12px; padding: .6rem .9rem; margin-top: .5rem; font-size: .9rem; }
/* connexion */
.auth-panel { position: relative; overflow: hidden; border-radius: 32px; padding: 2.4rem 2.2rem; min-height: 470px; background: linear-gradient(140deg, #F3E9FF, #FFE6F0 60%, #E3F4FF); border: 2px solid #fff; box-shadow: var(--shadow); animation: fadeUp .7s ease both; }
.auth-panel .brand { font-size: 1.5rem; font-weight: 800; color: #6F5BB8; } .auth-panel .brand-heart { display: inline-block; animation: beat 1.3s ease-in-out infinite; }
@keyframes beat { 0%,100% { transform: scale(1); } 15% { transform: scale(1.25); } 30% { transform: scale(1); } 45% { transform: scale(1.18); } }
.auth-panel .ecg { width: 100%; height: 56px; margin: 1rem 0 .4rem; } .auth-panel .pitch { font-size: 1.25rem; font-weight: 700; color: var(--ink); margin: .6rem 0 1rem; line-height: 1.35; }
.auth-panel ul { list-style: none; padding: 0; margin: 0 0 1.2rem; } .auth-panel li { margin: .55rem 0; color: #5A5478; } .auth-panel .foot { font-size: .78rem; color: var(--muted); }
.auth-title { font-size: 1.7rem; font-weight: 800; margin: 0; } .auth-sub { color: var(--muted); margin: .2rem 0 .8rem; }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation-duration: .001ms !important; animation-iteration-count: 1 !important; transition: none !important; } .gauge .fg { stroke-dashoffset: var(--off); } .xbar, .hb .f { width: var(--w); } }
</style>
<div class="bg-blobs"><i></i><i></i><i></i><i></i></div>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def fmt(text: str) -> str:
    """Échappe le HTML puis met en forme **gras** et sauts de ligne (sûr pour du texte saisi par l'utilisateur)."""
    t = escape(str(text))
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    return t.replace("\n", "<br>")


ECG_SVG = '<svg class="ecg" viewBox="0 0 300 60" preserveAspectRatio="none"><path class="ecg-line" d="M0 30 H70 L82 30 L92 8 L104 52 L114 30 H170 L180 30 L190 14 L200 44 L210 30 H300"/></svg>'


def pct(p: float) -> str:
    """Probabilité affichée : jamais 0 % ni 100 % (un modèle n'est jamais certain)."""
    v = max(1, min(99, round(p * 100)))
    return f"{v} %"
