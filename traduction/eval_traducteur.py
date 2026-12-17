"""Traduit les 200 phrases du jeu de test et calcule chrF++ / BLEU.

Usage (dans C:\\VizWiz, environnement venv_traduction actif) :
    python eval_traducteur.py                 # entree BLIP nettoyee (par defaut)
    python eval_traducteur.py --brut          # entree BLIP telle quelle
    python eval_traducteur.py --beams 4
    python eval_traducteur.py --modele facebook/nllb-200-distilled-600M

Entree  : jeu_test_traduction_v2.xlsx (ou .csv ; jamais modifie)
Sorties : dossier resultats_traduction/
    traductions_<modele>_beams<N>.xlsx   -> anglais, brouillon, reference, traduction du modele
    scores_<modele>_beams<N>.json       -> scores + temps

Deux scores sont calcules :
  - OFFICIEL   : contre darija_reference, lignes statut = valide uniquement.
  - PROVISOIRE : contre darija_brouillon (brouillons IA non verifies). Sert seulement
                 a voir une tendance avant la relecture ; NE PAS le citer comme resultat.
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from tableaux import ecrire_xlsx, lire_table  # tableaux.py doit etre dans le meme dossier

hf_logging.set_verbosity_error()


def nettoyer(t):
    """Remet en forme la sortie brute de BLIP avant traduction (sans changer le sens)."""
    t = t.strip()
    t = re.sub(r"\s+'\s*s\b", "'s", t)            # person ' s -> person's
    t = re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", t)    # t - shirt -> t-shirt
    t = re.sub(r'"\s*(.*?)\s*"', r'"\1"', t)       # " heuvege " -> "heuvege"
    t = re.sub(r"'\s+(.*?)\s+'", r"'\1'", t)       # ' sliders ' -> 'sliders'
    t = re.sub(r"\s+([.,])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t)
    if t:
        t = t[0].upper() + t[1:]
    if t and t[-1] not in ".!?":
        t += "."
    return t


def lire_jeu(chemin):
    df = pd.DataFrame(lire_table(chemin)).fillna("").astype(str)
    attendues = {"id", "anglais", "darija_brouillon", "darija_reference", "statut",
                 "utiliser_pour_metriques"}
    manquantes = attendues - set(df.columns)
    if manquantes:
        raise SystemExit(f"Colonnes manquantes dans {chemin} : {sorted(manquantes)}")
    if df["id"].duplicated().any():
        raise SystemExit("Des id sont en double dans le jeu de test.")
    if (df["anglais"].str.strip() == "").any():
        raise SystemExit("Certaines lignes n'ont pas de phrase anglaise.")
    df["utiliser_pour_metriques"] = df["utiliser_pour_metriques"].str.lower().isin(["true", "1", "vrai"])
    return df


def traduire(phrases, modele, beams, taille_lot):
    nllb = "nllb" in modele.lower()
    tok = AutoTokenizer.from_pretrained(modele, src_lang="eng_Latn") if nllb \
        else AutoTokenizer.from_pretrained(modele)
    model = AutoModelForSeq2SeqLM.from_pretrained(modele)
    model.eval()
    options = {"max_new_tokens": 64, "num_beams": beams, "no_repeat_ngram_size": 3}
    if nllb:
        options["forced_bos_token_id"] = tok.convert_tokens_to_ids("ary_Arab")

    sorties = []
    t0 = time.perf_counter()
    for i in range(0, len(phrases), taille_lot):
        lot = phrases[i:i + taille_lot]
        entree = tok(lot, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.inference_mode():
            gen = model.generate(**entree, **options)
        sorties += tok.batch_decode(gen, skip_special_tokens=True)
        print(f"  {min(i + taille_lot, len(phrases))}/{len(phrases)} phrases traduites")
    duree = time.perf_counter() - t0
    return [s.strip() for s in sorties], duree


def scores(predictions, references):
    if not references:
        return None
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    chrf = sacrebleu.corpus_chrf(predictions, [references], word_order=2)  # chrF++
    return {"n_phrases": len(references), "chrF++": round(chrf.score, 2), "BLEU": round(bleu.score, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", default="jeu_test_traduction_v2.xlsx")
    p.add_argument("--modele", default="atlasia/Terjman-Large-v2.0")
    p.add_argument("--beams", type=int, default=1)
    p.add_argument("--lot", type=int, default=8, help="phrases traduites ensemble")
    p.add_argument("--brut", action="store_true",
                   help="traduire la sortie BLIP sans nettoyage (comportement de la 1re version)")
    args = p.parse_args()

    df = lire_jeu(args.jeu)
    print(f"{len(df)} phrases lues dans {args.jeu}")
    print(f"Modele : {args.modele} | beams = {args.beams}")

    df["anglais_envoye"] = df["anglais"] if args.brut else df["anglais"].map(nettoyer)
    print("Entree :", "brute" if args.brut else "nettoyee (person's, t-shirt, majuscule, point final)")
    df["traduction"], duree = traduire(df["anglais_envoye"].tolist(), args.modele, args.beams, args.lot)

    garde = df["utiliser_pour_metriques"]
    valides = garde & (df["statut"].str.strip().str.lower() == "valide") & (df["darija_reference"].str.strip() != "")
    brouillons = garde & (df["darija_brouillon"].str.strip() != "")

    resultat = {
        "modele": args.modele,
        "beams": args.beams,
        "entree": "brute" if args.brut else "nettoyee",
        "jeu_test": args.jeu,
        "temps_total_s": round(duree, 1),
        "temps_moyen_par_phrase_s": round(duree / len(df), 3),
        "officiel_contre_references_validees": scores(
            df.loc[valides, "traduction"].tolist(), df.loc[valides, "darija_reference"].tolist()),
        "provisoire_contre_brouillons_IA": scores(
            df.loc[brouillons, "traduction"].tolist(), df.loc[brouillons, "darija_brouillon"].tolist()),
        "note": "Le score provisoire compare a des brouillons non verifies : indicatif uniquement.",
    }

    dossier = Path("resultats_traduction")
    dossier.mkdir(exist_ok=True)
    court = re.split(r"[\\/]", args.modele.rstrip("\\/"))[-1]  # marche pour un id HF ou un dossier Windows
    nom = f"{court}_beams{args.beams}_{'brut' if args.brut else 'nettoye'}"
    colonnes = ["id", "categorie", "cas_special", "anglais", "anglais_envoye", "traduction", "darija_brouillon",
                "darija_reference", "statut"]
    colonnes = [c for c in colonnes if c in df.columns]
    ecrire_xlsx(dossier / f"traductions_{nom}.xlsx", df[colonnes].to_dict("records"), colonnes,
                colonnes_arabes={"traduction", "darija_brouillon", "darija_reference"},
                larges={"id": 7, "categorie": 12, "cas_special": 12, "anglais": 40, "anglais_envoye": 40,
                        "traduction": 42, "darija_brouillon": 42, "darija_reference": 42, "statut": 11})
    (dossier / f"scores_{nom}.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=2),
                                               encoding="utf-8")

    print("\n===== RESULTATS =====")
    print(f"Temps moyen : {resultat['temps_moyen_par_phrase_s']} s par phrase")
    off = resultat["officiel_contre_references_validees"]
    print("Officiel   :", off if off else "aucune reference validee pour l'instant")
    print("Provisoire :", resultat["provisoire_contre_brouillons_IA"], "(contre brouillons IA)")
    print(f"Fichiers ecrits dans : {dossier.resolve()}")


if __name__ == "__main__":
    main()
