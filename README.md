# 💗 Clinique Pulse — plateforme hospitalière Streamlit

Une plateforme en **français**, au look **pastel animé**, où **Pulse** (l'assistante santé) mène une conversation par spécialité,
puis **explique** son résultat. Deux rôles : **patient(e)** et **médecin**.

| Spécialité | Notebook d'origine | Modèle | Données |
|---|---|---|---|
| 🩺 Médecine générale | `Disease3.0` | MLP 64-32, **dialogue adaptatif** | 41 maladies, 131 symptômes |
| 🫀 Cardiologie | `heart_disease_knn_taguchi` | KNN (plan Taguchi → k=7, 70/15/15) | heart.csv (918) |
| 🫘 Néphrologie | `notebook_ckd_ann` | ANN 15 neurones sigmoïde | ckd.csv (400) |
| 🩸 Diabète | `WOOOOOOOOO` | XGBoost + calibration, réadmission < 30 j | diabetic_data.csv (≈ 99 000 séjours) |
| 🌙 Santé mentale | `Projet_Depression_Etudiants` | LightGBM (hyperparamètres Optuna du notebook) | 4 464 étudiants |
| 😴 Sommeil | `TP_ANN_Narcolepsie` | MLP 64-32-16 | ⚠️ **données de démo** (voir plus bas) |

## Lancer

```bash
pip install -r requirements.txt
python seed_demo.py        # (facultatif) comptes + consultations de démonstration
streamlit run app.py
```
ou `run.sh` (Linux/macOS) / `run.bat` (Windows). Docker : `docker build -t pulse . && docker run -p 8501:8501 -e DOCTOR_CODE=votre-code pulse`.

**Comptes de démo** (après `seed_demo.py`) : `patient@pulse.demo` / `Patient123` · `medecin@pulse.demo` / `Medecin123`.
**Créer un médecin** : onglet « Créer un compte » → Médecin → code d'invitation = variable `DOCTOR_CODE` (défaut `PULSE-MEDECIN` : **changez-la**).

## Ce que fait chaque rôle

- **Patient(e)** : choisit une spécialité → converse avec Pulse (boutons, curseurs, liste de symptômes) → voit le résultat expliqué →
  **choisit d'envoyer ou non** la consultation à un médecin → retrouve tout dans « Mon historique » (partage / retrait / suppression, notes du médecin).
- **Médecin** : ne voit **que** les consultations partagées. Tableau de bord, file triée (urgent d'abord), dossier complet
  (résultat, explication, réponses, conversation), **note** visible par le patient, statut relue / à suivre, suivi par patient.

## Explicabilité (XAI)

Indépendante du modèle (marche pour KNN, ANN, XGBoost, LightGBM) — voir `core.py` :

1. **Valeurs de Shapley par permutations** (explication locale) : chaque réponse reçoit une contribution en points de probabilité par rapport à un
   profil de référence ; **référence + Σ contributions = résultat** (testé). Affichée en barres animées + cascade (waterfall).
2. **Importance globale par permutation** (calculée à l'entraînement, stockée dans `artifacts/*.json`) : baisse d'AUC quand on mélange une variable.
3. **« Et si… ? »** : scénarios contrefactuels (ex. tension à 120 mmHg) + **simulateur** à curseurs qui recalcule le risque en direct.
4. Les **limites** des modèles sont documentées ci-dessous et dans `artifacts/*.json` (champ `caveat`) ; la démo sommeil est signalée par un badge « DÉMO » dans l'interface.

## Sécurité des patients

- Question d'alerte au début (cardiologie, santé mentale) et détection de **signes d'alerte** par symptômes → message d'urgence **190 (SAMU)**, sans estimation.
- Mots de passe hachés (scrypt), blocage 5 min après 5 erreurs, code d'invitation médecin, texte saisi toujours échappé.
- Rappel permanent : outil **pédagogique**, pas un diagnostic.

## Choix de conception et limites — à lire

- **Jeux de données** : heart, CKD et dépression viennent de vos fichiers. Le jeu *symptômes* est `Training.csv` du dépôt `itachi9604/healthcare-chatbot`
  (mêmes données que le dataset Kaggle utilisé dans `Disease3.0`, sous forme binaire). Le jeu *diabète* est une copie publique du jeu UCI « Diabetes 130-US ».
- **Sommeil = démo** : je n'ai pas pu récupérer `narkolepsi_dataset.csv` (Kaggle). La spécialité tourne sur des **données simulées** à partir de connaissances
  cliniques générales (badge « DÉMO » partout, performances sans valeur). **Dépose le vrai fichier dans `data/narkolepsi_dataset.csv`** puis `python train_all.py --force` :
  le chatbot se reconstruit tout seul depuis ses colonnes (comme le notebook, qui détecte cible / ID / types).
- **Keras → scikit-learn** : les réseaux de neurones sont des `MLPClassifier` (pas de TensorFlow, ~500 Mo en moins). Dropout remplacé par régularisation L2 + arrêt précoce.
- **Symptômes** : le jeu ne contient que **304 profils distincts** (4 920 lignes dupliquées) : l'accuracy de 100 % du notebook est trompeuse. Le modèle final est entraîné avec
  des symptômes masqués au hasard pour résister aux tableaux incomplets du chatbot (≈ 89 % top-1 / 97 % top-3 avec 40 % des symptômes retirés).
- **Santé mentale** : `Health_condition` sépare presque parfaitement les classes (Critique = 100 % de cas, Bon = 0 %) ; sans elle l'AUC tombe à ≈ 0,74. Le modèle du notebook
  est conservé tel quel, mais ce biais est signalé dans l'interface. `Home_division` (régions du Bangladesh) et `Cost_without_study` ne sont pas demandés (valeur typique utilisée) ;
  la moyenne /20 est convertie vers l'échelle /4 du jeu de données.
- **Cardiologie** : si le patient ignore son cholestérol, on ne force pas `Cholesterol_manquant=1` (dans le jeu, c'est un indice de maladie) ; la médiane est imputée.
- **Diabète** : 17 variables sur 46 (celles qu'un patient peut donner), **sans la variable « race »** ; patients décédés / en soins palliatifs retirés ; séparation par patient ;
  probabilités **calibrées** (isotonique). Prédire une réadmission est difficile (AUC ≈ 0,67) : le score sert à prioriser, pas à prédire.
- **Néphrologie** : sans bilan sanguin, l'estimation est déclarée « limitée » plutôt que chiffrée.

## Structure

```
app.py            navigation, rôles            chat.py      moteur du chatbot Pulse
auth.py / db.py   comptes, consultations       ui.py        carte résultat, XAI, simulateur
style.py          thème pastel + animations    home.py · patient.py · medecin.py   pages
core.py           artefacts, Result, Shapley   domaines/    1 fichier par spécialité (questions + modèle + conclusion)
train_all.py      (ré)entraîne les modèles     seed_demo.py comptes de démo      tests/   36 tests
```
**Ajouter une spécialité** : copier `domaines/coeur.py`, définir `QUESTIONS`, `train`, `scorer`, `conclude`, l'ajouter à `domaines/__init__.py`.
Les modèles sont sauvegardés dans `artifacts/` et **réentraînés automatiquement** si les versions de scikit-learn / XGBoost / LightGBM changent.

## Tests

`python -m pytest tests -q` — 36 tests : comptes et confidentialité, additivité des explications, sens des effets, drapeaux d'urgence, dialogue adaptatif,
conversations complètes de chaque chatbot, partage / privé, relecture médecin, application complète. Versions testées : Python 3.12, Streamlit 1.68, scikit-learn 1.9, pandas 3.0.
