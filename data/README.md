# Données

Les images et annotations VizWiz-Captions ne sont pas incluses : téléchargez-les sur [vizwiz.org](https://vizwiz.org/tasks-and-datasets/image-captioning/).

`metadata/` contient ce qui permet de reproduire exactement les expériences :

| Fichier | Contenu |
|---|---|
| `split_images.json` | découpage par image : 18 293 train / 4 573 validation |
| `vocab.json` | vocabulaire des CNN-LSTM (10 878 tokens, construit sur le train uniquement) |
| `data_identity.json` | empreintes SHA-256 des annotations, du split et du vocabulaire, vérifiées par les notebooks |
| `pseudo_train_blip_professeur.json` | 18 293 descriptions générées par le BLIP professeur sur les images train (distillation et corpus de traduction) |
