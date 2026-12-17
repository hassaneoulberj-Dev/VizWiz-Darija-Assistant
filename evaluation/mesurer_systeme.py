"""Mesure le systeme complet contre le serveur V3 en marche, et enregistre les audios pour l'ecoute.

Le serveur doit tourner (LANCER_BLIP.cmd, LANCER_CNN_LSTM.cmd ou LANCER_DISTILLATION.cmd) ; noter le CODE affiche.
    python mesurer_systeme.py --code 123456 --images "C:\\VizWiz\\dossier_images_test"
Options : --adresse http://127.0.0.1:8000  --n 10 (photos)  --phrases 10 (phrases du jeu de test via /translate)
          --jeu "...\\jeu_test_traduction_v2.xlsx"  --sortie mesures_systeme

Produit dans mesures_systeme/<moteur>_<date>/ :
  - mesures.xlsx (ou .csv) : temps par photo (total, description, traduction, audio), erreurs, textes
  - resume.json            : moyennes, medianes, maxima, taux de reussite
  - audios/*.wav           : audios anglais et darija recus
  - grille_voix.xlsx       : a remplir en ecoutant (intelligibilite, naturel, texte lu en entier)
Utilise seulement la bibliotheque standard (+ openpyxl si present pour les .xlsx).
"""
import argparse
import base64
import csv
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def appel(adresse, chemin, code, corps, ctype, delai=300):
    req = urllib.request.Request(adresse.rstrip("/") + chemin, data=corps, method="POST" if corps else "GET",
                                 headers={"X-API-Key": code, **({"Content-Type": ctype} if ctype else {})})
    debut = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=delai) as r:
            return r.status, json.loads(r.read().decode("utf-8")), time.perf_counter() - debut
    except urllib.error.HTTPError as e:
        try:
            corps_err = json.loads(e.read().decode("utf-8"))
        except ValueError:
            corps_err = {"error": str(e)}
        return e.code, corps_err, time.perf_counter() - debut


def sauver_audio(b64, chemin):
    if not b64:
        return ""
    chemin.write_bytes(base64.b64decode(b64))
    return chemin.name


def ecrire(chemin, lignes, colonnes, listes=None):
    try:
        from tableaux import ecrire_xlsx
        ecrire_xlsx(chemin.with_suffix(".xlsx"), lignes, colonnes, listes=listes,
                    colonnes_arabes={"darija", "texte"}, larges={c: 22 for c in colonnes})
        return chemin.with_suffix(".xlsx")
    except ImportError:
        with open(chemin.with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=colonnes, delimiter=";", extrasaction="ignore")
            w.writeheader()
            w.writerows(lignes)
        return chemin.with_suffix(".csv")


def phrases_jeu(chemin, n):
    if n <= 0 or not chemin or not Path(chemin).is_file():
        return []
    try:
        from tableaux import lire_table
        return [r["anglais"] for r in lire_table(chemin)][:n]
    except ImportError:
        return []


def stats(valeurs):
    v = [x for x in valeurs if x is not None]
    if not v:
        return None
    return {"n": len(v), "moyenne": round(statistics.mean(v), 2), "mediane": round(statistics.median(v), 2),
            "max": round(max(v), 2), "min": round(min(v), 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adresse", default="http://127.0.0.1:8000")
    p.add_argument("--code", required=True, help="code de connexion affiche par le serveur")
    p.add_argument("--images", required=True, help="dossier de photos de test")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--phrases", type=int, default=10)
    p.add_argument("--jeu", default="jeu_test_traduction_v2.xlsx")
    p.add_argument("--sortie", default="mesures_systeme")
    a = p.parse_args()

    code_h, sante, _ = appel(a.adresse, "/health", a.code, None, None, 20)
    if code_h != 200:
        raise SystemExit(f"Serveur injoignable ou code refuse ({code_h}) : {sante}")
    moteur = str(sante.get("model") or sante.get("engine") or "serveur").split(" ")[0].replace("/", "-")
    dossier = Path(a.sortie) / f"{moteur}_{time.strftime('%Y%m%d_%H%M')}"
    (dossier / "audios").mkdir(parents=True, exist_ok=True)
    (dossier / "sante.json").write_text(json.dumps(sante, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Serveur :", json.dumps(sante, ensure_ascii=False)[:300])

    photos = sorted(f for f in Path(a.images).iterdir() if f.suffix.lower() in TYPES)[:a.n]
    if not photos:
        raise SystemExit(f"Aucune photo (.jpg/.png/.webp) dans {a.images}")
    lignes, voix = [], []
    for k, f in enumerate(photos, 1):
        statut, r, total = appel(a.adresse, "/caption", a.code, f.read_bytes(), TYPES[f.suffix.lower()])
        trad, aud = r.get("translation_seconds"), r.get("audio_seconds")
        serveur = r.get("seconds")
        desc = max(0.0, round(serveur - (trad or 0) - (aud or 0), 2)) if serveur is not None else None
        a_en = sauver_audio(r.get("audio_en", ""), dossier / "audios" / f"photo{k:02d}_en.wav")
        a_da = sauver_audio(r.get("audio_darija", ""), dossier / "audios" / f"photo{k:02d}_darija.wav")
        lignes.append({"type": "photo", "fichier": f.name, "http": statut, "temps_total_s": round(total, 2),
                       "temps_serveur_s": serveur, "description_s": desc, "traduction_s": trad, "audio_s": aud,
                       "caption": r.get("caption", ""), "darija": r.get("darija", ""),
                       "audio_en": bool(a_en), "audio_darija": bool(a_da),
                       "erreur": r.get("error") or r.get("translation_error") or r.get("audio_error") or "",
                       "alerte_traduction": r.get("translation_warning", "")})
        for nom, langue, texte in ((a_en, "anglais", r.get("caption", "")), (a_da, "darija", r.get("darija", ""))):
            if nom:
                voix.append({"fichier_audio": nom, "langue": langue, "texte": texte})
        print(f"  photo {k}/{len(photos)} : HTTP {statut}, {total:.1f} s (description {desc}, traduction {trad}, "
              f"audio {aud})")
        time.sleep(0.5)

    for k, phrase in enumerate(phrases_jeu(a.jeu, a.phrases), 1):
        corps = json.dumps({"caption": phrase}).encode("utf-8")
        statut, r, total = appel(a.adresse, "/translate", a.code, corps, "application/json")
        a_en = sauver_audio(r.get("audio_en", ""), dossier / "audios" / f"phrase{k:02d}_en.wav")
        a_da = sauver_audio(r.get("audio_darija", ""), dossier / "audios" / f"phrase{k:02d}_darija.wav")
        lignes.append({"type": "phrase", "fichier": f"phrase{k:02d}", "http": statut, "temps_total_s": round(total, 2),
                       "traduction_s": r.get("translation_seconds"), "audio_s": r.get("audio_seconds"),
                       "caption": phrase, "darija": r.get("darija", ""), "audio_en": bool(a_en),
                       "audio_darija": bool(a_da), "erreur": r.get("error") or r.get("audio_error") or "",
                       "alerte_traduction": r.get("translation_warning", "")})
        for nom, langue, texte in ((a_en, "anglais", phrase), (a_da, "darija", r.get("darija", ""))):
            if nom:
                voix.append({"fichier_audio": nom, "langue": langue, "texte": texte})
        print(f"  phrase {k} : HTTP {statut}, {total:.1f} s")
        time.sleep(0.5)

    cols = ["type", "fichier", "http", "temps_total_s", "temps_serveur_s", "description_s", "traduction_s", "audio_s",
            "caption", "darija", "audio_en", "audio_darija", "erreur", "alerte_traduction"]
    f_mes = ecrire(dossier / "mesures", lignes, cols)
    f_voix = ecrire(dossier / "grille_voix", voix,
                    ["fichier_audio", "langue", "texte", "intelligibilite_1_5", "naturel_1_5", "texte_lu_en_entier",
                     "remarque"],
                    listes={"intelligibilite_1_5": list("12345"), "naturel_1_5": list("12345"),
                            "texte_lu_en_entier": ["oui", "non"]})
    ph = [x for x in lignes if x["type"] == "photo"]
    resume = {
        "serveur": sante, "photos": len(ph), "phrases": len(lignes) - len(ph),
        "reussite_photos_%": round(100 * sum(x["http"] == 200 for x in ph) / max(1, len(ph)), 1),
        "textes_darija_%": round(100 * sum(bool(x["darija"]) for x in ph) / max(1, len(ph)), 1),
        "audio_complet_%": round(100 * sum(x["audio_en"] and x["audio_darija"] for x in ph) / max(1, len(ph)), 1),
        "temps_total_photo_s": stats([x["temps_total_s"] for x in ph if x["http"] == 200]),
        "temps_description_s": stats([x["description_s"] for x in ph]),
        "temps_traduction_s": stats([x["traduction_s"] for x in lignes]),
        "temps_audio_s": stats([x["audio_s"] for x in lignes]),
        "note": "Temps mesures depuis ce PC (pas de reseau Wi-Fi telephone). description_s = temps serveur - "
                "traduction - audio. Le texte s'affiche avant la fin des audios seulement si l'application le permet.",
    }
    (dossier / "resume.json").write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResume : {json.dumps({k: v for k, v in resume.items() if k != 'serveur'}, ensure_ascii=False, indent=1)}")
    print(f"Fichiers : {f_mes} ; {f_voix} ; audios dans {dossier / 'audios'}")


if __name__ == "__main__":
    main()
