"""Médecine générale — triage par symptômes avec dialogue ADAPTATIF (notebook Disease3.0, MLP 64-32).

Le chatbot ne pose pas une liste fixe de questions : à chaque réponse, le réseau de neurones recalcule les maladies
probables, puis Pulse demande le symptôme le plus informatif (celui dont la présence est la plus incertaine parmi
les maladies candidates), jusqu'à ce que le modèle soit assez sûr ou que 10 questions aient été posées.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

import core
from core import Result, shapley_permutations
from .base import Domain, Question
from .symptomes_fr import ALERTES, ALERTES_THORAX, MALADIES, SYMPTOMES

MAX_FOLLOW = 10
STOP_CONF = 0.90
norm_sym = lambda c: c.strip().replace(" ", "")
norm_dis = lambda d: " ".join(str(d).split())


def _load():
    df = pd.read_csv(core.DATA / "symptomes_training.csv")
    df.columns = [norm_sym(c) for c in df.columns]
    if "fluid_overload.1" in df.columns:  # colonne dupliquée dans le fichier source
        df["fluid_overload"] = (df["fluid_overload"] | df["fluid_overload.1"]).astype(int)
        df = df.drop(columns="fluid_overload.1")
    y = df.pop("prognosis").map(norm_dis)
    return df, y


def _mlp():
    return MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", max_iter=500, random_state=42, early_stopping=True)


def _augment(X: np.ndarray, y: np.ndarray, copies: int = 4, seed: int = 0):
    """Copies avec symptômes masqués au hasard : le chatbot raisonne sur des tableaux incomplets."""
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        keep = rng.uniform(0.4, 1.0, size=(len(X), 1))
        M = (rng.random(X.shape) < keep) | (X == 0)
        Xm = X * M
        empty = Xm.sum(1) == 0
        Xm[empty] = X[empty]
        Xs.append(Xm)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def _mask(X: np.ndarray, keep: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    Xm = X * ((rng.random(X.shape) < keep) | (X == 0))
    empty = Xm.sum(1) == 0
    Xm[empty] = X[empty]
    return Xm


def train():
    df, y = _load()
    syms = list(df.columns)
    classes = sorted(y.unique())
    X, yi = df.values.astype(np.float32), np.array([classes.index(v) for v in y])
    # (1) protocole du notebook : séparation aléatoire 80/20 — très optimiste car de nombreuses lignes sont des doublons
    a, b, c, d = train_test_split(X, yi, test_size=0.2, random_state=42, stratify=yi)
    acc_nb = accuracy_score(d, _mlp().fit(a, c).predict(b))
    # (2) protocole strict : on déduplique AVANT de séparer, puis on teste aussi avec 40 % de symptômes en moins
    uX, ui = np.unique(np.column_stack([X, yi]), axis=0)[:, :-1], np.unique(np.column_stack([X, yi]), axis=0)[:, -1].astype(int)
    a, b, c, d = train_test_split(uX, ui, test_size=0.2, random_state=42, stratify=ui)
    Xa, ya = _augment(a, c)
    m_eval = _mlp().fit(Xa, ya)
    acc_strict = accuracy_score(d, m_eval.predict(b))
    bm = _mask(b, 0.6)
    pm = m_eval.predict_proba(bm)
    top3 = float(np.mean([d[i] in np.argsort(pm[i])[-3:] for i in range(len(d))]))
    acc_masked = accuracy_score(d, pm.argmax(1))
    # modèle final : toutes les données + augmentation
    Xf, yf = _augment(X, yi)
    model = _mlp().fit(Xf, yf)
    prev = np.vstack([X[yi == k].mean(0) for k in range(len(classes))])
    meta = {
        "baseline": {},
        "metrics": {"n": int(len(X)), "n_uniques": int(len(uX)), "n_maladies": len(classes), "n_symptomes": len(syms), "accuracy_protocole_notebook": float(acc_nb),
                    "accuracy_sans_doublons": float(acc_strict), "accuracy_40pct_symptomes_masques": float(acc_masked), "top3_40pct_masques": top3,
                    "architecture": "MLP 64-32 · ReLU · Adam · arrêt précoce + augmentation par masquage"},
        "classes": classes, "symptoms": syms, "prev": prev.tolist(),
        "caveat": ("Le jeu de données est synthétique : il ne contient que %d profils de symptômes distincts (sur %d lignes). "
                   "Sur des profils complets le modèle est quasi parfait (%.0f %%) ; quand 40 %% des symptômes sont retirés, "
                   "il retrouve la bonne maladie en 1re position dans %.0f %% des cas et dans le top 3 dans %.0f %%. À interpréter avec prudence."
                   % (len(uX), len(X), acc_strict * 100, acc_masked * 100, top3 * 100)),
    }
    return model, meta


class SymptomesDomain(Domain):
    adaptive = True

    # -- utilitaires -------------------------------------------------------- #
    def _vec(self, present) -> np.ndarray:
        idx = {s: i for i, s in enumerate(self.meta["symptoms"])}
        v = np.zeros((1, len(idx)), dtype=np.float32)
        for s in present:
            if s in idx:
                v[0, idx[s]] = 1
        return v

    def present(self, answers: dict) -> list[str]:
        out = list(answers.get("_symptomes") or [])
        out += [k[2:] for k, v in answers.items() if k.startswith("s:") and v == "oui"]
        return out

    def asked(self, answers: dict) -> set:
        return set(answers.get("_symptomes") or []) | {k[2:] for k in answers if k.startswith("s:")}

    def n_follow(self, answers: dict) -> int:
        return sum(1 for k in answers if k.startswith("s:"))

    def proba(self, answers: dict) -> np.ndarray:
        return self.model.predict_proba(self._vec(self.present(answers)))[0]

    # -- dialogue adaptatif ------------------------------------------------- #
    def initial_question(self) -> Question:
        opts = sorted(((k, v) for k, v in SYMPTOMES.items()), key=lambda kv: kv[1])
        return Question("_symptomes", "Quels symptômes ressentez-vous en ce moment ? Choisissez-en **au moins deux** si possible.", "multi", short="Symptômes initiaux",
                        options=opts, meta=True, hint="Tapez pour chercher (ex. « fièvre », « toux »).")

    def next_question(self, answers: dict):
        if "_symptomes" not in answers:
            return self.initial_question()
        if answers.get("_stop") == "oui" or self.red_flag(answers):
            return None
        n = self.n_follow(answers)
        p = self.proba(answers)
        if n >= MAX_FOLLOW or (n >= 2 and p.max() >= STOP_CONF):
            return None
        prev = np.asarray(self.meta["prev"])  # (maladies × symptômes)
        q = p @ prev  # probabilité (selon le modèle) que chaque symptôme soit présent
        info = q * (1 - q)
        syms = self.meta["symptoms"]
        for s in self.asked(answers):
            if s in syms:
                info[syms.index(s)] = -1
        j = int(np.argmax(info))
        if info[j] < 0.02:
            return None
        key = syms[j]
        phr = ["Ressentez-vous aussi : **{}** ?", "Et pour **{}**, est-ce que cela vous concerne ?", "Avez-vous remarqué : **{}** ?"][n % 3]
        return Question(f"s:{key}", phr.format(SYMPTOMES[key].lower()), "yesno", meta=True, skippable=True, can_finish=True, finish_label="Ça suffit, voir le résultat")

    def progress(self, answers: dict) -> float:
        if "_symptomes" not in answers:
            return 0.0
        return min(0.15 + 0.85 * (self.n_follow(answers) / MAX_FOLLOW), 1.0)

    def red_flag(self, answers: dict):
        pres = set(self.present(answers))
        if pres & ALERTES or ("chest_pain" in pres and pres & ALERTES_THORAX):
            names = [SYMPTOMES[s].lower() for s in pres if s in ALERTES or (s == "chest_pain" and pres & ALERTES_THORAX)]
            names += [SYMPTOMES[s].lower() for s in pres if s in ALERTES_THORAX and "chest_pain" in pres]
            return ("Certains symptômes que vous décrivez (" + ", ".join(dict.fromkeys(names)) + ") peuvent traduire une urgence. "
                    "**Appelez le 190 (SAMU) ou rendez-vous immédiatement aux urgences.** Ne conduisez pas vous-même.")
        return None

    # -- XAI : contribution de chaque symptôme à la probabilité de la maladie principale ------------ #
    def explain(self, answers: dict, n_perm: int = 48) -> dict:
        pres = list(dict.fromkeys(self.present(answers)))
        top = int(np.argmax(self.proba(answers)))
        syms = self.meta["symptoms"]
        idx = {s: i for i, s in enumerate(syms)}

        def rows_to_p(rows):
            M = np.zeros((len(rows), len(syms)), dtype=np.float32)
            for r, row in enumerate(rows):
                for k, v in row.items():
                    M[r, idx[k]] = v
            return self.model.predict_proba(M)[:, top]

        out = shapley_permutations(rows_to_p, {s: 1 for s in pres}, {s: 0 for s in pres}, pres, n_perm=n_perm)
        for it in out["items"]:
            it["label"] = SYMPTOMES.get(it["key"], it["key"])
            it["value_text"] = "Présent"
        return out


def conclude(dom: SymptomesDomain, a: dict, flag):
    classes = dom.meta["classes"]
    p = dom.proba(a)
    order = np.argsort(p)[::-1]
    top = classes[order[0]]
    nom, desc, spec, urg, conseil = MALADIES[top]
    top3 = [(MALADIES[classes[i]][0], float(p[i])) for i in order[:3]]
    present = dom.present(a)
    expl = dom.explain(a)
    gen = ["Ceci n'est pas un diagnostic : seul un médecin peut le confirmer.", "Notez l'évolution de vos symptômes et consultez si cela s'aggrave."]
    if flag or urg == "urgent":
        msg = flag or f"Vos symptômes évoquent une situation potentiellement grave ({nom.lower()}). **Appelez le 190 (SAMU) sans attendre.**"
        return Result(dom.slug, f"Urgence possible : {nom}" if not flag else "Signes d'alerte", "urgent", msg + "\n\n" + desc, score=float(p[order[0]]), score_label="Confiance de l'analyse",
                      top=top3, explain=expl, advice=["Appelez le 190 immédiatement.", conseil], orientation="Urgences — SAMU 190", urgent=True)
    summ = desc
    if len(present) < 3:
        summ += " ⚠️ Peu de symptômes ont été signalés : l'estimation est peu fiable."
    elif float(p[order[0]]) < 0.5:
        summ += " Plusieurs maladies restent possibles : voyez la liste des autres pistes ci-dessous."
    return Result(dom.slug, f"{nom} — piste la plus probable", urg, summ, score=float(p[order[0]]), score_label="Confiance de l'analyse", top=top3, explain=expl,
                  advice=[conseil] + gen, orientation=spec)


DOMAIN = SymptomesDomain(
    slug="symptomes", title="Médecine générale", icon="🩺", color="#D6F0C9", accent="#6BB35A",
    tagline="Dites-moi où ça ne va pas",
    intro=["Bonjour, je suis **Pulse** 💗 Dites-moi quels symptômes vous gênent, je poserai ensuite quelques questions pour mieux comprendre.",
           "Je compare vos symptômes à 41 maladies courantes. Ce n'est pas un diagnostic."],
    specialty="Médecine générale", model_name="Réseau de neurones (MLP 64-32) · dialogue adaptatif", dataset_name="Disease Symptom Prediction (41 maladies, 131 symptômes)",
    questions=[], trainer=train, scorer=lambda m, r: np.zeros(len(r)), conclude=conclude,
)
