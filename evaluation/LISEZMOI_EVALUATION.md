# Évaluation complète — mode d'emploi et premiers résultats (10 décembre 2026)

Dossier : `C:\VizWiz\EVALUATION_COMPLETE`. Aucun fichier existant (modèles, prédictions, jeu de test) n'est modifié.

## 1. Déjà calculé : métriques automatiques des 4 modèles de description

Fichiers : `resultats_descriptions\resultats_descriptions.xlsx` (feuilles *metriques*, *comportement*, *comparaisons_CIDEr*, *notes*), `resultats_descriptions.json`, `figure_cider_ic95.png`.

Même validation interne pour tous : 4 573 images, mêmes 5 références, outil officiel COCO (`pycocoevalcap`, tokeniseur PTB).

| Modèle | BLEU-1 | BLEU-4 | METEOR | ROUGE-L [IC 95 %] | CIDEr-D [IC 95 %] |
|---|---|---|---|---|---|
| BLIP initial | 0,675 | 0,232 | 0,212 | 0,475 [0,470 – 0,480] | **0,712** [0,692 – 0,732] |
| BLIP continuation | 0,669 | 0,235 | 0,211 | 0,470 [0,465 – 0,474] | 0,709 [0,688 – 0,730] |
| CNN-LSTM (scratch), époque 25 | 0,501 | 0,099 | 0,130 | 0,347 [0,343 – 0,350] | 0,174 [0,165 – 0,185] |
| CNN-LSTM distillé, époque 27 | 0,533 | 0,121 | 0,143 | 0,370 [0,366 – 0,374] | 0,220 [0,209 – 0,232] |

Comparaisons appariées sur CIDEr (bootstrap, 1 000 tirages) :
- **BLIP initial vs BLIP continuation : aucune différence significative** (écart 0,003, IC [−0,009 ; 0,013], p ≈ 0,73). La continuation ne peut pas être présentée comme une amélioration.
- **Distillé vs scratch : la distillation est significativement meilleure** (+0,046 CIDEr, IC [0,035 ; 0,057], p < 0,001).
- BLIP dépasse nettement les deux CNN-LSTM (+0,49 à +0,54 CIDEr, p < 0,001).

Comportement :

| Modèle | Descriptions distinctes | Vocabulaire utilisé | Phrases avec trigramme répété | Longueur moyenne |
|---|---|---|---|---|
| BLIP initial | 4 094 (89,5 %) | 2 185 mots | 2,1 % | 10,7 mots |
| BLIP continuation | 4 199 (91,8 %) | 2 447 mots | 2,3 % | 10,8 mots |
| CNN-LSTM scratch | 2 121 (46,4 %) | 722 mots | 3,3 % | 10,7 mots |
| CNN-LSTM distillé | 2 099 (45,9 %) | 1 019 mots | 0,7 % | 10,6 mots |

Les CNN-LSTM réutilisent la même phrase pour plus de la moitié des images (descriptions génériques) ; la distillation élargit le vocabulaire (+41 %) et réduit les répétitions.

Limites à écrire dans le mémoire :
- Les meilleurs checkpoints ont été choisis sur cette même validation : scores légèrement optimistes (vrai pour les 4 modèles).
- SPICE non calculé (nécessite Java + téléchargement de Stanford CoreNLP ; option `--spice`).
- METEOR sans intervalle : son score global est agrégé par l'outil Java, pas une moyenne par image.
- Signalement des photos de mauvaise qualité (feuille *comportement*) : signal faible, car les références filtrées du projet en parlent rarement (235 images où au moins 1 annotateur sur 5 le mentionne) ; rappel 9 à 12 %. À confirmer par l'évaluation humaine.
- Les BLEU diffèrent un peu de ceux des notebooks (tokenisation officielle COCO) ; écart ≤ 0,005.

## 2. À faire : évaluation humaine des descriptions (2 à 3 h)

1. Ouvrir `grilles\evaluation_descriptions.html` dans le navigateur : 100 images, les 5 références, 4 descriptions codées A, B, C, D (ordre tiré au hasard pour chaque image, **en aveugle**).
2. Remplir `grilles\grille_descriptions.xlsx` (400 lignes, listes déroulantes) :
   - `objet_correct` oui/non ; `hallucination` oui/non (objet, texte, couleur ou personne inventés) ;
   - `couleur_correcte` oui/non/na ; `qualite_signalee` oui/non, ou na si la photo est correcte ;
   - `utilite_1_3` : 1 inutile ou trompeuse, 2 partiellement utile, 3 utile pour une personne aveugle.
3. **Ne pas ouvrir `codes_descriptions.json` avant d'avoir fini.**

## 3. À faire : traduction (Terjman de base, Terjman fine-tuné, Gemini)

Préalable indispensable : dans `C:\VizWiz\corpus_traduction\Nouveau dossier\jeu_test_traduction_v2.xlsx`, remplir `darija_reference` et mettre `statut = valide` sur au moins T001–T100 (aucune référence n'est validée à ce jour).

```powershell
C:\VizWiz\venv_traduction\Scripts\activate
cd "C:\VizWiz\corpus_traduction\Nouveau dossier"
$env:HF_HUB_OFFLINE = "1"
python eval_traducteur.py
python eval_traducteur.py --modele "C:\VizWiz\resultats_entrainement\Terjman\terjman_vizwiz"
cd C:\VizWiz\EVALUATION_COMPLETE
python evaluer_traductions.py lot-gemini
#   coller lots_gemini_test\lot_test_1.txt puis lot_test_2.txt dans Gemini (Hydrogen),
#   coller chaque réponse dans reponse_test_1.txt / reponse_test_2.txt (dossier Nouveau dossier\lots_gemini_test)
python evaluer_traductions.py importer-gemini
python evaluer_traductions.py scores     # chrF++ / BLEU officiels + IC + comparaisons
python evaluer_traductions.py grille     # grilles\grille_traduction.xlsx, en aveugle
```
Grille de traduction : `fidelite_1_5`, `naturel_1_5`, `erreur_grave` oui/non, `type_erreur` (objet_faux, mot_non_traduit, sens_perdu, ajout, arabe_standard, accord, autre, aucune). Ne pas ouvrir `codes_traduction.json` avant la fin.

## 4. À faire : temps de bout en bout et voix

1. Lancer le serveur V3 (`LANCER_BLIP.cmd`, puis `LANCER_CNN_LSTM.cmd`, puis `LANCER_DISTILLATION.cmd`) et noter le code.
2. Dans une autre fenêtre :
```powershell
C:\VizWiz\venv_traduction\Scripts\activate
cd C:\VizWiz\EVALUATION_COMPLETE
python mesurer_systeme.py --code <CODE> --images "C:\VizWiz\dossier_images_test" --jeu "C:\VizWiz\corpus_traduction\Nouveau dossier\jeu_test_traduction_v2.xlsx"
```
   → `mesures_systeme\<moteur>_<date>\` : `mesures.xlsx` (temps total, description, traduction, audio par photo), `resume.json` (moyenne, médiane, max, taux de réussite), `audios\*.wav`, `grille_voix.xlsx`.
3. Écouter les audios et remplir `grille_voix.xlsx` : `intelligibilite_1_5`, `naturel_1_5`, `texte_lu_en_entier`. Une seule session suffit pour les voix (BLIP).

Note : les audios déjà générés sont en cache dans le serveur ; une phrase identique revient instantanément. Pour mesurer le temps réel de Gemini TTS, utiliser des photos différentes.

## 5. Synthèse finale

```powershell
python analyser_evaluations.py
```
→ `grilles\resultats_humains.xlsx` : par modèle, objet correct (%), hallucinations (%), couleur, signalement de qualité, utilité ; par traducteur, fidélité, naturel, erreurs graves (%), types d'erreurs ; par langue, intelligibilité et naturel des voix. Pourcentages avec IC 95 % de Wilson, moyennes avec IC 95 % bootstrap.

Pour relancer les métriques automatiques : `python evaluer_descriptions.py` (chemins du PC par défaut ; Java nécessaire pour METEOR, sinon tokenisation simple et pas de METEOR).

## 6. Fichiers

| Fichier | Rôle |
|---|---|
| `evaluer_descriptions.py` | BLEU, METEOR, ROUGE-L, CIDEr, (SPICE), IC, comparaisons, comportement, figure |
| `preparer_grille_descriptions.py` | Page HTML + grille Excel en aveugle (100 images) |
| `evaluer_traductions.py` | Lots Gemini, import, scores officiels chrF++/BLEU, grille en aveugle |
| `mesurer_systeme.py` | Temps de bout en bout contre le serveur V3 + audios + grille voix |
| `analyser_evaluations.py` | Pourcentages et moyennes avec IC à partir des grilles remplies |
| `tableaux.py` | Lecture/écriture Excel (listes déroulantes) |

Dépendances (venv_traduction) : `pip install pycocoevalcap pandas numpy openpyxl matplotlib sacrebleu`. Java est facultatif (METEOR, tokeniseur officiel).
