# Corpus d'entraînement anglais → darija (pour fine-tuner Terjman-Large)

## Fichiers
- `glossaire_vizwiz_darija_v2.xlsx` : 254 termes fréquents dans VizWiz avec leur traduction darija imposée.
- `corpus_traduction.py` : sélection des phrases, brouillons Gemini, export pour relecture.

## Installation (une seule fois)
Dossier conseillé : `C:\VizWiz\corpus_traduction\` (nouveau dossier ; le jeu de test
`jeu_test_traduction_v2.xlsx` reste dans `C:\VizWiz\`).

```powershell
cd C:\VizWiz
.\venv_traduction\Scripts\activate
pip install google-genai openpyxl
mkdir corpus_traduction
cd corpus_traduction
```
Copier les deux fichiers dans ce dossier.

## Étape 0 — Valider le glossaire (avant tout appel Gemini)
Ouvrir `glossaire_vizwiz_darija_v2.xlsx` dans Excel. Pour chaque ligne : corriger `darija` si besoin,
puis mettre `statut = valide`. Enregistrer (format .xlsx, Ctrl+S).
Les lignes dont `note` contient « ماشي … » sont les erreurs déjà vues chez Terjman.

## Étape 1 — Sélectionner 4 000 phrases
```powershell
python corpus_traduction.py selectionner --pseudo "C:\VizWiz\resultats_entrainement\DISTILLATION\Reprise Finale\DISTILLATION_REPRISE_50\pseudo_train.json" --split "C:\VizWiz\resultats_entrainement\DISTILLATION\Reprise Finale\DISTILLATION_REPRISE_50\split_images.json"
```
Contrôles faits par le script : images du train uniquement (arrêt si une image de validation apparaît),
phrases nettoyées comme dans `eval_traducteur.py`, doublons et phrases dégénérées retirés,
**toute phrase identique à une phrase du jeu de test retirée** (360 cas trouvés à l'essai).

## Étape 2 — Brouillons Gemini
```powershell
$env:GEMINI_API_KEY = "ta_cle"          # seulement dans cette fenêtre, jamais dans un fichier
python corpus_traduction.py traduire --limite 40
```
Vérifier quelques lignes de `corpus_gemini.jsonl` (ou faire l'étape 3) avant de tout lancer :
```powershell
python corpus_traduction.py traduire
```
- 20 phrases par appel, environ 200 appels pour 4 000 phrases.
- Si le quota est atteint, le script s'arrête proprement : relancer plus tard, il reprend tout seul.
- Choisir les modèles : `--modeles "gemini-4-hydrogen,gemini-3.8-flash"` (noms de ta configuration
  serveur ; vérifier qu'ils sont accessibles dans ton projet AI Studio).
- Vérifier aussi dans les conditions d'utilisation de l'API Gemini ce qu'elles disent de l'usage des
  réponses pour entraîner un modèle.

## Étape 3 — Préparer la relecture
```powershell
python corpus_traduction.py exporter
```
`corpus_relecture.xlsx` : les 400 lignes `a_relire_prioritaire = True` sont en haut
(la moitié contient un mot piège : wine, scissors, knob, soup, wallet…).
Pour chaque ligne relue : écrire la bonne traduction dans `darija_corrige` (ou recopier si elle est
bonne), `statut = valide`. Relancer `exporter` après de nouvelles traductions ne perd pas les
relectures déjà faites.

## Ensuite
Notebook Kaggle de fine-tuning : lignes validées + brouillons Gemini, validation interne prise dans
ce corpus, évaluation finale sur les 200 phrases du jeu de test (jamais utilisées à l'entraînement).
