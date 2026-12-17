# Assistant visuel VizWiz — description de scènes en anglais et en darija marocaine

Assistant pour les personnes aveugles ou malvoyantes : on prend une photo avec un téléphone Android, un PC décrit la scène en anglais, traduit la description en **darija marocaine** et renvoie les deux versions en texte et en audio.

Le projet compare **trois modèles de description d'images** entraînés sur **VizWiz-Captions**, puis ajoute un **quatrième modèle, de traduction anglais → darija** (Terjman fine-tuné), qui tourne en local sur le PC.

| # | Modèle | Rôle | Notebook |
|---|---|---|---|
| 1 | **BLIP** préentraîné puis fine-tuné | description d'image | [`notebooks/01_BLIP`](notebooks/01_BLIP) |
| 2 | **CNN-LSTM** entraîné depuis zéro | description d'image | [`notebooks/02_CNN_LSTM`](notebooks/02_CNN_LSTM) |
| 3 | **CNN-LSTM distillé** (élève guidé par BLIP) | description d'image | [`notebooks/03_DISTILLATION`](notebooks/03_DISTILLATION) |
| 4 | **Terjman-Large v2.0** fine-tuné | traduction anglais → darija | [`notebooks/04_TERJMAN`](notebooks/04_TERJMAN) |

---

## 1. Architecture

![Architecture client-serveur](docs/architecture.png)

```mermaid
flowchart LR
    A["📱 Téléphone Android (Java)<br/>caméra ou galerie"] -- "Wi-Fi local, port 8000<br/>POST /caption + X-API-Key" --> B
    subgraph PC["💻 Serveur Python sur le PC"]
        B["Modèle visuel<br/>BLIP · CNN-LSTM · distillé"] --> C["Description anglaise"]
        C --> D["Terjman fine-tuné<br/>traduction locale EN → darija"]
    end
    C --> E["☁️ Gemini TTS<br/>audio anglais"]
    D --> F["☁️ Gemini TTS<br/>audio darija"]
    E & F --> G["Réponse JSON<br/>textes + audios WAV"]
    G -- "PC → téléphone" --> H["📱 Affichage et écoute<br/>(MediaPlayer)"]
```

| Étape | Où elle s'exécute | Détail |
|---|---|---|
| Photo | Téléphone | Caméra ou galerie, envoi des octets de l'image au PC |
| Modèle visuel | PC (CPU ou GPU) | Un seul modèle chargé à la fois : `blip`, `cnn_lstm` ou `distillation` |
| Traduction | PC, **hors ligne** | Terjman fine-tuné sur des descriptions VizWiz |
| Voix | **En ligne** (Gemini TTS) | Audios anglais et darija générés **en parallèle**, mis en cache sur le PC |
| Retour | PC → téléphone | JSON avec les textes et les audios WAV encodés en base64 |
| Écoute | Téléphone | Choix Darija / English, relecture, lecture automatique |

Points importants :

- La photo **ne quitte pas le réseau local** : elle est traitée en mémoire sur le PC et n'est pas enregistrée. Gemini reçoit uniquement des **textes** (pour la voix), jamais l'image.
- La clé Gemini reste **sur le PC** (variable d'environnement ou presse-papiers au lancement). Elle n'est ni dans l'APK ni dans le dépôt.
- Le téléphone s'authentifie avec un **code de connexion** généré à chaque démarrage du serveur (en-tête `X-API-Key`).
- Sans clé Gemini, le serveur fonctionne quand même : textes anglais et darija, sans audio.

---

## 2. Aperçu de l'application

![Aperçu de l'interface](docs/screenshots/apercu_interface.jpg)

| Accueil | Analyse en cours | Résultat darija | Résultat anglais |
|---|---|---|---|
| ![](docs/screenshots/01_accueil.jpg) | ![](docs/screenshots/02_analyse_en_cours.jpg) | ![](docs/screenshots/03_resultat_darija.jpg) | ![](docs/screenshots/04_resultat_anglais.jpg) |

| Autre scène (darija) | Lecture audio | Autre scène (anglais) | Autre scène (darija) |
|---|---|---|---|
| ![](docs/screenshots/05_sucre_darija.jpg) | ![](docs/screenshots/06_lecture_audio.jpg) | ![](docs/screenshots/07_stylo_anglais.jpg) | ![](docs/screenshots/08_bureau_darija.jpg) |

Vidéo de démonstration (40 s) : [`docs/demo/demo_application_40s.mp4`](docs/demo/demo_application_40s.mp4).

> Les captures viennent de la démonstration enregistrée avec la version où la traduction passait encore par Gemini (d'où la mention « Traduction Gemini »). Le serveur V3 de ce dépôt traduit avec Terjman en local, avec **le même protocole HTTP** : l'application est identique.

---

## 3. Les modèles

### Données communes

- **VizWiz-Captions** : photos prises par des personnes aveugles, 5 descriptions humaines par image.
- Après filtrage : **18 293 images d'entraînement**, **4 573 images de validation**, même découpage par image pour tous les modèles ([`data/metadata/split_images.json`](data/metadata/split_images.json)).
- Vocabulaire des modèles CNN-LSTM : **10 878 tokens**, construit uniquement sur les références d'entraînement ([`data/metadata/vocab.json`](data/metadata/vocab.json)). BLIP utilise son propre tokenizer.
- Une empreinte SHA-256 des annotations, du split et du vocabulaire ([`data_identity.json`](data/metadata/data_identity.json)) est vérifiée par chaque notebook pour éviter de mélanger des expériences.

### 3.1 BLIP fine-tuné

- Départ : `Salesforce/blip-image-captioning-base` (~224 M paramètres).
- Encodeur visuel ViT **gelé**, décodeur textuel ajusté sur VizWiz (prédiction du token suivant).
- Génération : `num_beams=1`, `max_new_tokens=39`.
- Notebooks : `01_blip_finetuning.ipynb` (entraînement de référence) et `02_blip_continuation.ipynb` (quelques époques de plus, sans gain significatif).

### 3.2 CNN-LSTM entraîné depuis zéro

- 5 convolutions 3×3 (32 → 256 canaux), GroupNorm + ReLU, pooling global, projection 256 → 512.
- Embedding 512, vecteur visuel concaténé à chaque mot, LSTM 512, dropout 0,3.
- ~15,4 M paramètres, **aucun poids préentraîné**. Label smoothing 0,05, ColorJitter léger.
- Entraînement par sessions Kaggle de 11 h avec reprise exacte (`last.pt`) jusqu'à 50 époques cumulées. Meilleur checkpoint retenu : **époque 25**.
- Notebooks : `01_cnn_lstm_scratch` → `02_cnn_lstm_continuation` → `03_cnn_lstm_reprise_50_epoques`.

### 3.3 CNN-LSTM distillé (élève guidé par BLIP)

- Même architecture que 3.2, initialisée au hasard.
- Le BLIP fine-tuné sert de **professeur figé** : il génère une pseudo-description pour chaque image d'entraînement.
- **Distillation de séquences** (les vocabulaires diffèrent, donc pas de KL sur les logits) :
  `loss = 0.7 × CE(descriptions humaines) + 0.3 × CE(pseudo-descriptions de BLIP)`.
- Le professeur n'est pas nécessaire à l'inférence. Meilleur checkpoint retenu : **époque 27**.
- Notebooks : `01_distillation_kd05_version_initiale` (première version, poids 0,5/0,5) et `02_distillation_kd03_50_epoques` (version finale, 0,7/0,3, reprise jusqu'à 50 époques).

### 3.4 Terjman fine-tuné (traduction anglais → darija)

- Départ : [`atlasia/Terjman-Large-v2.0`](https://huggingface.co/atlasia/Terjman-Large-v2.0) (Marian, ~240 M paramètres).
- Corpus : phrases générées par le BLIP professeur sur des images **train** uniquement, brouillons darija produits avec Gemini, **148 paires corrigées à la main**, glossaire de **254 termes** validés. **1 486 paires** au total (1 338 train / 148 validation).
- Fine-tuning : AdamW, LR 3e-5, batch 16, 3 époques, GPU T4 Kaggle.
- Les phrases du jeu de test viennent d'images de **validation** et ont été retirées du corpus.
- Scripts du corpus et de l'évaluation : [`traduction/`](traduction).

---

## 4. Résultats

### Descriptions — test indépendant (2 000 images du val officiel VizWiz, jamais utilisées pour choisir un modèle)

Métriques officielles COCO (`pycocoevalcap`, tokeniseur PTB).

| Modèle | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | Phrases distinctes |
|---|---:|---:|---:|---:|---:|---:|
| **BLIP fine-tuné** | **0,679** | **0,228** | **0,214** | **0,475** | **0,712** | 91 % |
| CNN-LSTM (scratch) | 0,502 | 0,097 | 0,130 | 0,348 | 0,171 | 57 % |
| CNN-LSTM distillé | 0,540 | 0,117 | 0,142 | 0,367 | 0,216 | 54 % |

- La **distillation améliore nettement l'élève** : CIDEr-D +0,045, IC 95 % [+0,031 ; +0,058] (bootstrap apparié, 5 000 tirages). BLEU-4 +20 %.
- BLIP reste très au-dessus des deux CNN-LSTM, qui produisent souvent des phrases génériques.

### Descriptions — validation interne (4 573 images, sert au choix des checkpoints)

| Modèle | BLEU-4 | ROUGE-L | CIDEr-D [IC 95 %] |
|---|---:|---:|---|
| BLIP initial | 0,232 | 0,475 | 0,712 [0,692 – 0,732] |
| BLIP continuation | 0,235 | 0,470 | 0,709 [0,688 – 0,730] |
| CNN-LSTM scratch (ép. 25) | 0,099 | 0,347 | 0,174 [0,165 – 0,185] |
| CNN-LSTM distillé (ép. 27) | 0,121 | 0,370 | 0,220 [0,209 – 0,232] |

La continuation de BLIP n'apporte **aucune différence significative** (p ≈ 0,73) : le BLIP initial est le modèle utilisé par le serveur.

Courbes d'apprentissage, exemples et prédictions : [`results/`](results).

### Traduction (Terjman)

| Validation du fine-tuning (148 phrases) | chrF++ | BLEU |
|---|---:|---:|
| Terjman de base | 42,1 | 15,2 |
| Terjman fine-tuné (époque 3) | 77,6 | 64,8 |

> ⚠️ Ce score est **optimiste** : la validation est surtout composée de brouillons Gemini relus, du même style que l'entraînement. Le jeu de test de 200 phrases ([`traduction/jeu_test_traduction_v2.xlsx`](traduction/jeu_test_traduction_v2.xlsx)) doit être complété par des références validées par des locuteurs marocains avant de publier un score final. Sur le PC : ~0,66 s par phrase sur CPU.

---

## 5. Structure du dépôt

```text
VizWiz-Darija-Assistant/
├── notebooks/                  # entraînement des 4 modèles (Kaggle / Colab, GPU)
│   ├── 01_BLIP/
│   ├── 02_CNN_LSTM/
│   ├── 03_DISTILLATION/
│   └── 04_TERJMAN/
├── server/                     # serveur Python V3 (vision + Terjman + Gemini TTS)
├── android/                    # application Android Java (Android Studio)
├── traduction/                 # construction du corpus EN–darija, glossaire, jeu de test
├── evaluation/                 # métriques COCO, test indépendant, grilles d'évaluation humaine
├── results/                    # métriques, historiques, figures et prédictions de chaque modèle
├── data/metadata/              # split, vocabulaire, empreintes, pseudo-descriptions du professeur
├── models/                     # emplacement des poids (non versionnés, voir models/README.md)
└── docs/                       # architecture, captures d'écran, vidéo de démo
```

---

## 6. Reproduire l'entraînement

1. **Données** : télécharger VizWiz-Captions (`train.json` et images `train/`) sur le [site officiel VizWiz](https://vizwiz.org/tasks-and-datasets/image-captioning/). Les ajouter comme Dataset Kaggle (ou dans Google Drive), avec `split_images.json` et `vocab.json` de [`data/metadata/`](data/metadata).
2. **BLIP** : `notebooks/01_BLIP/01_blip_finetuning.ipynb`, GPU, cellules dans l'ordre. Le ZIP final contient `best_blip/`.
3. **CNN-LSTM** : `notebooks/02_CNN_LSTM/`, dans l'ordre 01 → 02 → 03. Le notebook 03 se relance tant que 50 époques ne sont pas atteintes : ajouter le dossier de sortie précédent en entrée, il reprend depuis `last.pt`.
4. **Distillation** : `notebooks/03_DISTILLATION/02_distillation_kd03_50_epoques.ipynb`. Entrées : les données, plus le BLIP fine-tuné dans un dossier `BLIP_professeur/` (`data_identity.json` + `best_blip/`). Première session avec `RESUME_DIR` vide.
5. **Terjman** : accepter les conditions d'accès de `atlasia/Terjman-Large-v2.0` sur Hugging Face, puis lancer `notebooks/04_TERJMAN/finetune_terjman_vizwiz.ipynb` avec `traduction/corpus_relecture.xlsx` en entrée.

Chaque notebook vérifie l'identité des données et refuse une reprise incompatible. Les cellules de configuration contiennent les chemins à adapter (Kaggle `/kaggle/input/...` ou Drive).

---

## 7. Lancer le serveur (Windows)

```powershell
# depuis la racine du dépôt
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r server\requirements.txt
```

1. Placer les poids dans `models/` comme décrit dans [`models/README.md`](models/README.md).
2. Vérifier [`server/configuration.json`](server/configuration.json) : les chemins relatifs partent du dossier `server/`.
3. Double-cliquer `server\LANCER_BLIP.cmd` (ou `LANCER_CNN_LSTM.cmd`, `LANCER_DISTILLATION.cmd`).
4. Quand c'est demandé, copier la clé Gemini (Google AI Studio) dans le presse-papiers puis appuyer sur Entrée. On peut aussi définir `GEMINI_API_KEY` avant le lancement. Entrée sans clé = serveur sans audio.
5. Noter l'**adresse** et le **code de connexion** affichés.

Le PC et le téléphone doivent être sur le même réseau privé (par exemple le point d'accès mobile de Windows : `http://192.168.137.1:8000`), et le pare-feu doit autoriser le port 8000.

Tests sans poids ni clé : `python server\test_v3.py` et `python server\test_server.py`.

### API HTTP

| Méthode | Route | Corps | Réponse |
|---|---|---|---|
| GET | `/health` | — | modèle chargé, appareil, traducteur |
| POST | `/caption` | octets de l'image (≤ 20 Mo) | `caption`, `darija`, `audio_en`, `audio_darija` (WAV base64), temps, modèles utilisés, erreurs éventuelles |
| POST | `/translate` | JSON `{"caption": "..."}` | traduction et audios d'une description donnée |

Toutes les requêtes portent l'en-tête `X-API-Key: <code de connexion>`.

---

## 8. Application Android

- Projet Android Studio dans [`android/`](android), package `ma.vizwiz.assistant`, Java, `minSdk 26`, `targetSdk 34`, sans dépendance externe.
- Ouvrir `android/` dans Android Studio (JDK 21), laisser Gradle synchroniser, puis **Run** sur un téléphone en mode développeur, ou **Build > Build APK(s)**.
- Dans l'application : **Connexion au PC** → adresse du serveur + code de connexion → **Prendre une photo** ou **Choisir une image** → **Décrire la photo** → choisir **Darija** ou **English** → **Réécouter**.

---

## 9. Limites

- Les descriptions peuvent être fausses ou inventer des objets. L'application **ne vérifie pas la sécurité** d'une situation et ne remplace ni une canne ni une aide humaine.
- Une traduction fidèle d'une description fausse reste fausse : Terjman traduit le texte, il ne regarde pas l'image.
- Le système n'est **pas entièrement local** : la voix utilise Gemini TTS (connexion Internet, quotas du projet Google AI Studio).
- La qualité de la darija doit encore être confirmée par une évaluation humaine sur le jeu de test.
- Le transport téléphone → PC est en HTTP : à utiliser uniquement sur un réseau privé.

---

## 10. Licences et crédits

- **VizWiz-Captions** : voir les conditions sur [vizwiz.org](https://vizwiz.org) et citer Gurari et al., *Captioning Images Taken by People Who Are Blind*, ECCV 2020.
- **BLIP** : [`Salesforce/blip-image-captioning-base`](https://huggingface.co/Salesforce/blip-image-captioning-base) (Li et al., 2022).
- **Terjman-Large v2.0** : [atlasia](https://huggingface.co/atlasia/Terjman-Large-v2.0), licence **CC BY-NC 4.0** → le modèle fine-tuné est réservé à un **usage non commercial**.
- **Gemini API / Gemini TTS** : soumis aux conditions d'utilisation de Google. Les brouillons de traduction du corpus ont été produits avec Gemini puis relus.
- Code du projet : licence à choisir avant publication (ajouter un fichier `LICENSE`).
