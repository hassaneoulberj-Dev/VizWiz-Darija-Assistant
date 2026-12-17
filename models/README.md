# Poids des modèles

Les poids ne sont **pas versionnés** dans Git : ils sont trop lourds (BLIP ~900 Mo, Terjman ~960 Mo, `last.pt` ~250 Mo) et GitHub refuse les fichiers de plus de 100 Mo. Publiez-les plutôt dans une **Release GitHub** ou sur **Hugging Face Hub**, puis placez-les ici.

Structure attendue par `server/configuration.json` :

```text
models/
├── blip/
│   └── best_blip/                # export Hugging Face du BLIP fine-tuné
│       ├── model.safetensors      # à ajouter
│       ├── config.json            # déjà présent
│       ├── generation_config.json # déjà présent
│       ├── processor_config.json  # déjà présent
│       ├── tokenizer.json         # déjà présent
│       └── tokenizer_config.json  # déjà présent
├── cnn_lstm/
│   └── best.pt                    # checkpoint "scratch", époque 25 (~62 Mo)
├── distillation/
│   └── best.pt                    # checkpoint "distilled", époque 27 (~62 Mo)
└── terjman_vizwiz/
    ├── model.safetensors          # à ajouter
    └── config, tokenizer, source.spm, target.spm, vocab.json, rapport_finetuning.json  # déjà présents
```

- Le serveur charge les `best.pt` avec `torch.load(..., weights_only=True)` et vérifie leur champ `kind` (`scratch` ou `distilled`) et l'architecture `cnn5_lstm_v1`.
- `last.pt` ne sert qu'à reprendre un entraînement ; il n'est pas nécessaire pour le serveur.
- Terjman fine-tuné hérite de la licence **CC BY-NC 4.0** de `atlasia/Terjman-Large-v2.0` : usage non commercial uniquement.
