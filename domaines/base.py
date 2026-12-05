"""Cadre commun des « domaines » médicaux : questions du chatbot, modèle, résultat, XAI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

import core
from core import Result, shapley_permutations


@dataclass
class Question:
    key: str
    text: str  # message de Pulse (français)
    kind: str = "choice"  # choice | yesno | number | multi
    short: str = ""  # libellé court pour l'explication (XAI)
    options: list = field(default_factory=list)  # [(valeur, libellé)]
    unit: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    default: float | None = None
    decimals: int = 0
    hint: str = ""
    skippable: bool = False
    skip_label: str = "Je ne sais pas"
    group: str = ""  # permet « passer le reste » du groupe
    group_label: str = "Passer tout le bilan"
    show_if: Callable[[dict], bool] | None = None
    meta: bool = False  # question de dialogue (non utilisée comme variable du modèle)
    can_finish: bool = False  # propose « Terminer ici » (interrogatoire adaptatif)
    finish_label: str = "Terminer ici"

    def label_for(self, value) -> str:
        if value is None:
            return self.skip_label
        if self.kind == "yesno":
            return "Oui" if value == "oui" else "Non"
        if self.kind == "choice":
            return dict(self.options).get(value, str(value))
        if self.kind == "number":
            v = f"{value:.{self.decimals}f}".replace(".", ",") if self.decimals else f"{int(round(value))}"
            return f"{v} {self.unit}".strip()
        if self.kind == "multi":
            d = dict(self.options)
            return ", ".join(d.get(x, x) for x in value) or "Aucun"
        return str(value)


class Domain:
    """Un domaine = un chatbot + un modèle + une explication."""

    adaptive = False

    def __init__(
        self,
        slug: str,
        title: str,
        icon: str,
        color: str,
        accent: str,
        tagline: str,
        intro: list[str],
        specialty: str,
        model_name: str,
        dataset_name: str,
        questions: list[Question],
        trainer: Callable,
        scorer: Callable,
        conclude: Callable,
        modifiable: list[dict] | None = None,
        red_flag: Callable[[dict], str | None] | None = None,
        demo: bool = False,
        artifact_key: str | None = None,
    ):
        self.slug, self.title, self.icon = slug, title, icon
        self.color, self.accent, self.tagline = color, accent, tagline
        self.intro, self.specialty = intro, specialty
        self.model_name, self.dataset_name = model_name, dataset_name
        self.questions = questions
        self._trainer, self._scorer, self._conclude = trainer, scorer, conclude
        self.modifiable = modifiable or []
        self._red_flag = red_flag
        self.demo = demo
        self.artifact_key = artifact_key or slug
        self._cache = None

    # -- modèle ------------------------------------------------------------ #
    def load(self):
        if self._cache is None:
            got = core.load_artifact(self.artifact_key)
            if got is None:
                got = self._trainer()
                core.save_artifact(self.artifact_key, got[0], got[1])
                got = core.load_artifact(self.artifact_key)
            self._cache = got
        return self._cache

    @property
    def model(self):
        return self.load()[0]

    @property
    def meta(self) -> dict:
        return self.load()[1]

    @property
    def baseline(self) -> dict:
        return self.meta["baseline"]

    # -- dialogue ---------------------------------------------------------- #
    def qmap(self) -> dict:
        return {q.key: q for q in self.questions}

    def visible(self, answers: dict) -> list[Question]:
        return [q for q in self.questions if q.show_if is None or q.show_if(answers)]

    def next_question(self, answers: dict) -> Question | None:
        for q in self.visible(answers):
            if q.key not in answers:
                return q
        return None

    def progress(self, answers: dict) -> float:
        vis = self.visible(answers)
        done = sum(1 for q in vis if q.key in answers)
        return done / max(len(vis), 1)

    def red_flag(self, answers: dict) -> str | None:
        return self._red_flag(answers) if self._red_flag else None

    # -- scoring ----------------------------------------------------------- #
    def feature_keys(self) -> list[str]:
        return [q.key for q in self.questions if not q.meta]

    def answered_features(self, answers: dict) -> dict:
        qm = self.qmap()
        return {k: v for k, v in answers.items() if k in qm and not qm[k].meta and v is not None}

    def full_row(self, answers: dict) -> dict:
        return {**self.baseline, **self.answered_features(answers)}

    def proba_rows(self, rows: list[dict]) -> np.ndarray:
        return np.asarray(self._scorer(self.model, rows), dtype=float)

    def score(self, answers: dict) -> float:
        return float(self.proba_rows([self.full_row(answers)])[0])

    # -- XAI --------------------------------------------------------------- #
    def explain(self, answers: dict, n_perm: int = 48) -> dict:
        feats = self.answered_features(answers)
        out = shapley_permutations(self.proba_rows, self.full_row(answers), self.baseline, list(feats), n_perm=n_perm)
        qm = self.qmap()
        for it in out["items"]:
            q = qm[it["key"]]
            it["label"] = q.short or q.key
            it["value_text"] = q.label_for(feats[it["key"]])
        return out

    def whatif(self, answers: dict, p_now: float) -> list[dict]:
        """Scénarios contrefactuels : que se passe-t-il si un facteur modifiable passait à sa valeur cible ?"""
        feats = self.answered_features(answers)
        qm = self.qmap()
        res = []
        for m in self.modifiable:
            k = m["key"]
            if k not in feats or feats[k] == m["target"]:
                continue
            if "only_if" in m and not m["only_if"](feats[k]):
                continue
            p2 = float(self.proba_rows([{**self.full_row(answers), k: m["target"]}])[0])
            if p_now - p2 >= 0.01:
                res.append(
                    {
                        "label": m["label"],
                        "from": qm[k].label_for(feats[k]),
                        "to": qm[k].label_for(m["target"]),
                        "delta": p2 - p_now,
                    }
                )
        res.sort(key=lambda d: d["delta"])
        return res[:4]

    # -- conclusion -------------------------------------------------------- #
    def result(self, answers: dict) -> Result:
        flag = self.red_flag(answers)
        r = self._conclude(self, answers, flag)
        r.demo_data = self.demo
        return r
