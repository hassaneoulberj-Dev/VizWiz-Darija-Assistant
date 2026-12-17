"""Test independant : les 4 modeles de description sur la VALIDATION OFFICIELLE VizWiz (images jamais vues).

Pourquoi : la validation interne (4 573 images prises dans le train officiel) a servi a choisir les checkpoints.
La validation officielle VizWiz n'a servi a rien : c'est notre "examen final".

Etapes (dans le venv du projet, depuis ce dossier) :
    python test_independant.py preparer --annotations "CHEMIN\\val.json" --images "CHEMIN\\val"
    python test_independant.py generer --modele tous
    python test_independant.py evaluer

Regles :
- memes references que pour l'entrainement : legendes is_rejected / is_precanned retirees, espaces normalises,
  legendes sans mot retirees (copie exacte de read_rows() des notebooks) ;
- memes reglages de generation que la validation interne (BLIP : greedy, max_new_tokens=39 ; CNN-LSTM : greedy) ;
- on ne change AUCUN modele et AUCUN reglage apres avoir vu ces scores.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = Path(r"C:\VizWiz\resultats_entrainement")
SERVEUR = RACINE / "VizWiz_Gemini_20261127" / "SERVEUR_V3_TERJMAN"
EVALUATION = Path(r"C:\VizWiz\EVALUATION_COMPLETE")

MODELES = {
    "blip": ("BLIP initial", "blip", RACINE / "BLIP" / "01_BLIP_STANDARD_SANS_BACKUP"),
    "blip_continuation": ("BLIP continuation", "blip", RACINE / "BLIP" / "01_BLIP_AMELIORE_5_Epoch"),
    "cnn_lstm": ("CNN-LSTM (scratch)", "cnn_lstm", RACINE / "CNN_LSTM" / "CNN_LSTM_REPRISE_50_11H"),
    "distillation": ("CNN-LSTM distille", "distillation",
                     RACINE / "DISTILLATION" / "Reprise Finale" / "DISTILLATION_REPRISE_50"),
}
ECHANTILLON = ICI / "echantillon_test.json"
PREDICTIONS = ICI / "predictions"
GRAINE = 2026


# --------------------------------------------------------------------------- 1. preparer
def words(text):  # identique aux notebooks
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def read_rows(path):  # identique a read_rows() des notebooks CNN-LSTM / BLIP / distillation
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    refs = defaultdict(list)
    for a in obj["annotations"]:
        if not a.get("is_rejected", False) and not a.get("is_precanned", False):
            c = " ".join(a["caption"].split())
            if words(c):
                refs[a["image_id"]].append(c)
    rows = [dict(id=im["id"], name=Path(im["file_name"]).name, refs=refs[im["id"]])
            for im in obj["images"] if refs[im["id"]]]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Annotations vides ou IDs dupliques")
    return rows, len(obj["images"])


def preparer(a):
    ann, dossier = Path(a.annotations), Path(a.images)
    if not ann.is_file():
        sys.exit(f"Fichier introuvable : {ann}")
    if not dossier.is_dir():
        sys.exit(f"Dossier d'images introuvable : {dossier}")
    rows, total = read_rows(ann)
    if not all(r["name"].startswith("VizWiz_val_") for r in rows):
        sys.exit("Ce fichier ne contient pas que des images VizWiz_val_ : est-ce bien val.json ?")
    presentes = {p.name for p in dossier.iterdir() if p.is_file()}
    manquantes = [r["name"] for r in rows if r["name"] not in presentes]
    if manquantes:
        sys.exit(f"{len(manquantes)} images absentes de {dossier} (ex. {manquantes[:3]}). Dezipper val.zip en entier.")
    print(f"val.json : {total} images, {len(rows)} gardees apres filtrage des references.")
    if a.tout or a.nombre >= len(rows):
        choix = rows
    else:
        choix = random.Random(GRAINE).sample(rows, a.nombre)
    choix = sorted(choix, key=lambda r: r["id"])
    if ECHANTILLON.exists() and not a.remplacer:
        sys.exit(f"{ECHANTILLON.name} existe deja. Ajouter --remplacer pour le refaire (efface le tirage precedent).")
    ECHANTILLON.write_text(json.dumps({"annotations": str(ann), "images": str(dossier), "graine": GRAINE,
                                       "nombre": len(choix), "lignes": choix}, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(f"OK : {len(choix)} images tirees (graine {GRAINE}) -> {ECHANTILLON.name}")


# --------------------------------------------------------------------------- 2. generer
def charger_echantillon():
    if not ECHANTILLON.is_file():
        sys.exit("Lancer d'abord : python test_independant.py preparer ...")
    e = json.loads(ECHANTILLON.read_text(encoding="utf-8"))
    return e["lignes"], Path(e["images"])


class Blip:
    def __init__(self, dossier, device):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor
        self.torch = torch
        d = dossier / "best_blip" if (dossier / "best_blip").is_dir() else dossier
        self.device = device
        self.processor = BlipProcessor.from_pretrained(str(d), local_files_only=True)
        self.model = BlipForConditionalGeneration.from_pretrained(str(d), local_files_only=True)
        self.model.to(device).eval().requires_grad_(False)

    def decrire(self, images):  # memes reglages que la validation interne et le serveur
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=39,
                                      min_length=0, repetition_penalty=1.0, no_repeat_ngram_size=0)
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


class Etudiant:
    def __init__(self, dossier, device, kind):
        sys.path.insert(0, str(SERVEUR))
        from student_engine import StudentEngine
        self.e = StudentEngine(dossier, device=device, kind=kind)

    def decrire(self, images):
        e = self.e
        with e.torch.inference_mode():
            x = e.torch.stack([e.preprocess(im) for im in images]).to(e.device)
            return [e.decode(ids, e.inverse) for ids in e.model.generate(x, max_len=e.max_len)]


def generer_un(cle, lignes, dossier_images, device, lot):
    nom, kind, dossier = MODELES[cle]
    if not dossier.is_dir():
        print(f"ABSENT : {nom} -> {dossier}")
        return
    PREDICTIONS.mkdir(exist_ok=True)
    sortie = PREDICTIONS / f"{cle}.csv"
    faites = set()
    if sortie.is_file():
        with open(sortie, encoding="utf-8", newline="") as f:
            faites = {int(r["image_id"]) for r in csv.DictReader(f)}
    reste = [r for r in lignes if r["id"] not in faites]
    print(f"\n=== {nom} : {len(faites)} deja faites, {len(reste)} a faire")
    if not reste:
        return
    import torch
    from PIL import Image
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    t0 = time.perf_counter()
    moteur = Blip(dossier, device) if kind == "blip" else Etudiant(dossier, device, kind)
    print(f"Modele charge en {time.perf_counter() - t0:.0f} s sur {device}")
    nouveau = not sortie.is_file()
    t0, n = time.perf_counter(), 0
    with open(sortie, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "image", "references", "prediction"])
        if nouveau:
            w.writeheader()
        for i in range(0, len(reste), lot):
            paquet = reste[i:i + lot]
            images = []
            for r in paquet:  # meme lecture que les notebooks : convert('RGB'), sans rotation EXIF
                with Image.open(dossier_images / r["name"]) as im:
                    images.append(im.convert("RGB").copy())
            for r, p in zip(paquet, moteur.decrire(images)):
                w.writerow(dict(image_id=r["id"], image=r["name"],
                                references=json.dumps(r["refs"], ensure_ascii=False), prediction=p))
            f.flush()
            n += len(paquet)
            dt = time.perf_counter() - t0
            print(f"\r  {len(faites) + n}/{len(lignes)} images  ({dt / n:.2f} s/image, "
                  f"reste ~{(len(reste) - n) * dt / n / 60:.0f} min)", end="", flush=True)
    print(f"\n  Termine -> {sortie}")


def generer(a):
    lignes, dossier_images = charger_echantillon()
    cles = list(MODELES) if a.modele == "tous" else [a.modele]
    # les CNN-LSTM d'abord : ils sont rapides
    for cle in sorted(cles, key=lambda c: MODELES[c][1] == "blip"):
        generer_un(cle, lignes, dossier_images, a.device, a.lot if MODELES[cle][1] == "blip" else 32)


# --------------------------------------------------------------------------- 3. evaluer
def evaluer(a):
    lignes, _ = charger_echantillon()
    ids = {r["id"] for r in lignes}
    args = []
    for cle, (nom, _, _) in MODELES.items():
        p = PREDICTIONS / f"{cle}.csv"
        if not p.is_file():
            print(f"Pas encore de predictions pour {nom} : ignore")
            continue
        with open(p, encoding="utf-8", newline="") as f:
            faites = {int(r["image_id"]) for r in csv.DictReader(f)}
        if faites != ids:
            sys.exit(f"{nom} : {len(faites & ids)}/{len(ids)} images faites. Relancer : "
                     f"python test_independant.py generer --modele {cle}")
        args += ["--modele", f"{nom}={p}"]
    if not args:
        sys.exit("Aucune prediction. Lancer d'abord : python test_independant.py generer --modele tous")
    script = EVALUATION / "evaluer_descriptions.py"
    if not script.is_file():
        sys.exit(f"Introuvable : {script}")
    cmd = [sys.executable, str(script), *args, "--jeu", "test", "--sortie", str(ICI / "resultats_test")]
    sys.exit(subprocess.call(cmd, cwd=str(EVALUATION)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="etape", required=True)
    a = s.add_parser("preparer", help="filtrer val.json et tirer les images du test")
    a.add_argument("--annotations", required=True, help="chemin de val.json (annotations officielles)")
    a.add_argument("--images", required=True, help="dossier des images dezippees de val.zip")
    a.add_argument("--nombre", type=int, default=2000, help="nombre d'images tirees (defaut 2000)")
    a.add_argument("--tout", action="store_true", help="prendre toutes les images")
    a.add_argument("--remplacer", action="store_true", help="refaire le tirage (deconseille apres generation)")
    a.set_defaults(f=preparer)
    g = s.add_parser("generer", help="descriptions des modeles (reprend la ou il s'est arrete)")
    g.add_argument("--modele", choices=[*MODELES, "tous"], default="tous")
    g.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    g.add_argument("--lot", type=int, default=8, help="images par lot pour BLIP")
    g.set_defaults(f=generer)
    e = s.add_parser("evaluer", help="BLEU, METEOR, ROUGE-L, CIDEr + IC + comparaisons")
    e.set_defaults(f=evaluer)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
