"""Prepare l'evaluation humaine EN AVEUGLE des descriptions sur les 100 images fixes.

Produit dans grilles/ :
  - evaluation_descriptions.html  : chaque image + ses 5 references + les descriptions codees A, B, C, D
  - grille_descriptions.xlsx      : une ligne par (image, code) a remplir (listes deroulantes)
  - codes_descriptions.json       : correspondance code -> modele (NE PAS OUVRIR avant d'avoir fini)
L'ordre des codes est tire au hasard pour chaque image (graine fixe) : on ne sait pas quel modele on note.

Usage : python preparer_grille_descriptions.py [--modele "Nom=chemin\\predictions_validation.csv" ...]
         [--html "chemin\\evaluation_humaine.html"] [--ids "chemin\\echantillon_humain_ids.json"]
"""
import argparse
import ast
import html
import json
import random
import re
from pathlib import Path

import pandas as pd

from evaluer_descriptions import MODELES, RACINE
from tableaux import ecrire_xlsx

GRAINE = 2026
HTML_DEFAUT = RACINE / "CNN_LSTM" / "CNN_LSTM_REPRISE_50_11H" / "evaluation_humaine.html"
IDS_DEFAUT = RACINE / "CNN_LSTM" / "CNN_LSTM_REPRISE_50_11H" / "echantillon_humain_ids.json"
COLONNES = ["image_id", "image", "code", "description", "objet_correct", "hallucination",
            "couleur_correcte", "qualite_signalee", "utilite_1_3", "remarque"]
CONSIGNES = """Pour chaque description (sans chercher a savoir de quel modele elle vient) :
- objet_correct     : oui si l'objet principal est bien identifie, sinon non
- hallucination     : oui si la description invente un objet, un texte, une couleur ou une personne absents
- couleur_correcte  : oui / non ; na si aucune couleur n'est donnee
- qualite_signalee  : si la photo est floue, sombre ou inutilisable : oui si la description le dit, non sinon ;
                      na si la photo est correcte
- utilite_1_3       : 1 = inutile ou trompeuse, 2 = partiellement utile, 3 = utile pour une personne aveugle"""


def images_du_html(chemin):
    s = Path(chemin).read_text(encoding="utf-8")
    blocs = re.findall(r"<h2>(.*?)</h2>\s*<img src=\"(data:image/[^\"]+)\"", s)
    return {nom.strip(): src for nom, src in blocs}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", action="append")
    p.add_argument("--html", default=str(HTML_DEFAUT))
    p.add_argument("--ids", default=str(IDS_DEFAUT))
    p.add_argument("--sortie", default="grilles")
    a = p.parse_args()

    modeles = dict(x.split("=", 1) for x in a.modele) if a.modele else {k: str(v) for k, v in MODELES.items()}
    modeles = {k: v for k, v in modeles.items() if Path(v).is_file()}
    if len(modeles) < 2:
        raise SystemExit("Il faut au moins 2 fichiers predictions_validation.csv.")
    ids = json.loads(Path(a.ids).read_text(encoding="utf-8"))
    preds = {k: pd.read_csv(v).set_index("image_id") for k, v in modeles.items()}
    images = images_du_html(a.html) if Path(a.html).is_file() else {}
    ref = next(iter(preds.values()))
    manquants = [i for i in ids if any(i not in d.index for d in preds.values())]
    if manquants:
        raise SystemExit(f"Images de l'echantillon absentes des predictions : {manquants[:5]}")

    lettres = "ABCDEFGH"[:len(modeles)]
    rng = random.Random(GRAINE)
    lignes, codes, blocs = [], {}, []
    for i in ids:
        noms = list(modeles)
        rng.shuffle(noms)
        codes[str(i)] = dict(zip(lettres, noms))
        nom_img = str(ref.at[i, "image"])
        refs = ast.literal_eval(ref.at[i, "references"])
        items = []
        for lettre, nom in zip(lettres, noms):
            desc = str(preds[nom].at[i, "prediction"])
            lignes.append({"image_id": i, "image": nom_img, "code": lettre, "description": desc,
                           "_bande": len(blocs) % 2 == 1})
            items.append(f"<li><b>{lettre}</b> — {html.escape(desc)}</li>")
        img = f'<img src="{images[nom_img]}" alt="{html.escape(nom_img)}">' if nom_img in images else \
            "<p><i>(image absente du fichier HTML source)</i></p>"
        blocs.append(f'<section id="{i}"><h2>{len(blocs) + 1}. image {i} — {html.escape(nom_img)}</h2>{img}'
                     f'<p class="refs"><b>References humaines :</b><br>{"<br>".join(html.escape(r) for r in refs)}</p>'
                     f'<ul>{"".join(items)}</ul></section>')

    dossier = Path(a.sortie)
    dossier.mkdir(exist_ok=True)
    page = ("<!doctype html><meta charset='utf-8'><title>Evaluation humaine des descriptions</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:24px auto;color:#222}"
            "section{border-top:1px solid #ddd;padding:12px 0}img{max-width:420px;max-height:420px;display:block}"
            ".refs{color:#555;font-size:14px}li{margin:6px 0;font-size:16px}pre{background:#f6f6f6;padding:10px}</style>"
            f"<h1>Evaluation humaine en aveugle — {len(ids)} images, {len(modeles)} descriptions par image</h1>"
            f"<pre>{html.escape(CONSIGNES)}</pre>" + "".join(blocs))
    (dossier / "evaluation_descriptions.html").write_text(page, encoding="utf-8")
    (dossier / "codes_descriptions.json").write_text(json.dumps(
        {"attention": "ne pas ouvrir avant la fin de la notation", "graine": GRAINE, "codes": codes},
        ensure_ascii=False, indent=1), encoding="utf-8")
    listes = {"objet_correct": ["oui", "non"], "hallucination": ["oui", "non"],
              "couleur_correcte": ["oui", "non", "na"], "qualite_signalee": ["oui", "non", "na"],
              "utilite_1_3": ["1", "2", "3"]}
    ecrire_xlsx(dossier / "grille_descriptions.xlsx", lignes, COLONNES, listes=listes,
                larges={"image_id": 9, "image": 24, "code": 6, "description": 60, "objet_correct": 12,
                        "hallucination": 13, "couleur_correcte": 13, "qualite_signalee": 13,
                        "utilite_1_3": 10, "remarque": 30},
                surligner=lambda r: r["_bande"])  # une image sur deux en jaune pale
    print(f"{len(ids)} images x {len(modeles)} modeles = {len(lignes)} lignes -> {dossier.resolve()}")
    print(f"Images trouvees dans le HTML : {sum(1 for i in ids if str(ref.at[i, 'image']) in images)}/{len(ids)}")


if __name__ == "__main__":
    main()
