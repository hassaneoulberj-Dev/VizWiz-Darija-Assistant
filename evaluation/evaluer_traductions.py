"""Evaluation de la traduction anglais -> darija sur le jeu de test valide a la main.

Fichiers lus/ecrits dans C:\\VizWiz\\corpus_traduction\\Nouveau dossier (jeu de test,
resultats_traduction, lots_gemini_test) ; grilles/ dans le dossier courant. Etapes :
  1) python evaluer_traductions.py lot-gemini
        -> lots_gemini_test/lot_test_1.txt, lot_test_2.txt : a coller dans l'application Gemini (Hydrogen)
           reponses a coller dans reponse_test_1.txt, reponse_test_2.txt
  2) python evaluer_traductions.py importer-gemini
        -> resultats_traduction/traductions_Gemini-Hydrogen.xlsx
  3) Terjman : python eval_traducteur.py  (base)  et
               python eval_traducteur.py --modele "C:\\...\\Terjman\\terjman_vizwiz"   (fine-tune)
  4) python evaluer_traductions.py scores
        -> resultats_traduction/scores_officiels.xlsx : chrF++ et BLEU contre darija_reference (statut = valide),
           IC 95 % bootstrap, comparaisons appariees, nombre de mots anglais restes non traduits
  5) python evaluer_traductions.py grille
        -> grilles/grille_traduction.xlsx (en aveugle, codes A/B/C) + grilles/codes_traduction.json
Systemes compares = tous les fichiers resultats_traduction/traductions_*.xlsx (ou .csv), ou --systeme "Nom=fichier".
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import sacrebleu

from tableaux import ecrire_xlsx, lire_table

# Dossier de travail de la traduction (jeu de test, resultats de eval_traducteur.py).
DOSSIER_TRAD = Path(r"C:\VizWiz\corpus_traduction\Nouveau dossier")
if not DOSSIER_TRAD.is_dir() or Path("jeu_test_traduction_v2.xlsx").is_file():
    DOSSIER_TRAD = Path(".")
JEU = DOSSIER_TRAD / "jeu_test_traduction_v2.xlsx"
D_RES = DOSSIER_TRAD / "resultats_traduction"
D_LOTS = DOSSIER_TRAD / "lots_gemini_test"
GRAINE, N_BOOT = 2026, 1000
CONSIGNE = """Traduis ces descriptions d'images (produites automatiquement pour une personne aveugle)
de l'anglais vers la darija marocaine, en écriture arabe.
Règles : traduction fidèle (garder objets, couleurs, nombres, positions et incertitudes ; ne rien ajouter,
ne rien enlever, ne rien corriger) ; darija marocaine et non arabe standard ; marques, titres et mots écrits
sur les objets en lettres latines, inchangés.
FORMAT OBLIGATOIRE : une ligne par phrase, même ordre, exactement ainsi :
T001 | الترجمة
Aucun titre, aucun tableau, aucune explication."""


def nettoyer(t):
    t = str(t).strip()
    t = re.sub(r"\s+'\s*s\b", "'s", t)
    t = re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", t)
    t = re.sub(r'"\s*(.*?)\s*"', r'"\1"', t)
    t = re.sub(r"'\s+(.*?)\s+'", r"'\1'", t)
    t = re.sub(r"\s+([.,])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t)
    if t:
        t = t[0].upper() + t[1:]
    if t and t[-1] not in ".!?":
        t += "."
    return t


def jeu():
    if not JEU.is_file():
        raise SystemExit(f"{JEU} introuvable : lancer depuis le dossier qui le contient.")
    return lire_table(JEU)


# --------------------------------------------------------------------------- Gemini (application)
def lot_gemini(a):
    lignes = jeu()
    D_LOTS.mkdir(exist_ok=True)
    for k in range(0, len(lignes), 100):
        n = k // 100 + 1
        corps = "\n".join(f"{r['id']} | {nettoyer(r['anglais'])}" for r in lignes[k:k + 100])
        (D_LOTS / f"lot_test_{n}.txt").write_text(CONSIGNE + "\n\nPHRASES :\n" + corps + "\n", encoding="utf-8")
        rep = D_LOTS / f"reponse_test_{n}.txt"
        if not rep.exists():
            rep.write_text("", encoding="utf-8")
    print(f"Lots ecrits dans {D_LOTS.resolve()} : coller chaque lot_test_N.txt dans Gemini (Hydrogen), "
          "puis sa reponse dans reponse_test_N.txt")


def importer_gemini(a):
    lignes = {r["id"]: r for r in jeu()}
    motif = re.compile(r"^\W*(T\d{3})\W*?\s*(?:\|+|\t|:|-|–|—)\s*(.+?)\s*$")
    trad = {}
    for f in sorted(D_LOTS.glob("reponse_test_*.txt")):
        for ligne in f.read_text(encoding="utf-8-sig").splitlines():
            m = motif.match(ligne.replace("**", "").strip())
            if m and m.group(1) in lignes:
                trad[m.group(1)] = " ".join(m.group(2).split())
    manquants = [i for i in lignes if i not in trad]
    D_RES.mkdir(exist_ok=True)
    sortie = [{"id": i, "anglais": r["anglais"], "traduction": trad.get(i, "")} for i, r in lignes.items()]
    ecrire_xlsx(D_RES / "traductions_Gemini-Hydrogen.xlsx", sortie, ["id", "anglais", "traduction"],
                colonnes_arabes={"traduction"}, larges={"id": 7, "anglais": 50, "traduction": 50})
    print(f"{len(trad)}/{len(lignes)} traductions Gemini importees" +
          (f" ; manquantes : {', '.join(manquants[:15])}" if manquants else ""))


# --------------------------------------------------------------------------- systemes
def systemes(a):
    if a.systeme:
        return {k: Path(v) for k, v in (x.split("=", 1) for x in a.systeme)}
    out = {}
    for f in sorted(D_RES.glob("traductions_*")):
        if f.suffix.lower() in (".xlsx", ".csv"):
            nom = f.stem.replace("traductions_", "")
            out.setdefault(nom, f)  # .csv et .xlsx du meme nom : le premier trouve
    if not out:
        raise SystemExit(f"Aucun fichier traductions_* dans {D_RES} (lancer eval_traducteur.py / importer-gemini).")
    return out


def references():
    refs = {}
    for r in jeu():
        ok = r.get("statut", "").strip().lower() == "valide" and r.get("darija_reference", "").strip() \
            and r.get("utiliser_pour_metriques", "").strip().lower() in ("true", "1", "vrai")
        if ok:
            refs[r["id"]] = (r["anglais"], r["darija_reference"].strip())
    return refs


def mots_non_traduits(en, da):
    source = set(re.findall(r"[a-z0-9']+", en.lower()))
    return [w for w in re.findall(r"[A-Za-z][A-Za-z']{2,}", da) if w.lower() not in source] + \
           [w for w in re.findall(r"[A-Za-z][A-Za-z']{2,}", da) if w.lower() in COURANTS]


COURANTS = set("""table bottle can box package bag jar container label knob button remote control wallet napkin
napkins scissors phone screen computer laptop keyboard mouse shirt pants shoe shoes blanket carpet floor wall door
window bed chair couch counter food soup coffee beans wine beer soda water milk paper book card white black red
blue green yellow brown grey gray pink purple orange silver gold person hand holding blurry image picture""".split())


def scores(a):
    refs = references()
    if len(refs) < 20:
        raise SystemExit(f"Seulement {len(refs)} references validees dans {JEU} : en valider au moins 100 "
                         "(darija_reference + statut = valide) avant de calculer des scores officiels.")
    ids = sorted(refs)
    rng = np.random.default_rng(GRAINE)
    tirages = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    hyp, lignes = {}, []
    for nom, f in systemes(a).items():
        t = {r["id"]: str(r.get("traduction", "")).strip() for r in lire_table(f)}
        absents = [i for i in ids if not t.get(i)]
        if absents:
            print(f"  {nom} : {len(absents)} traductions manquantes (comptees vides)")
        h = [t.get(i, "") for i in ids]
        R = [refs[i][1] for i in ids]
        hyp[nom] = h
        chrf = sacrebleu.corpus_chrf(h, [R], word_order=2).score
        bleu = sacrebleu.corpus_bleu(h, [R]).score
        boot = [sacrebleu.corpus_chrf([h[k] for k in tir], [[R[k] for k in tir]], word_order=2).score
                for tir in tirages[:300]]
        nt = sum(bool(mots_non_traduits(refs[i][0], h[n])) for n, i in enumerate(ids))
        lignes.append({"systeme": nom, "n_phrases": len(ids), "chrF++": round(chrf, 2),
                       "chrF++ IC bas": round(float(np.percentile(boot, 2.5)), 2),
                       "chrF++ IC haut": round(float(np.percentile(boot, 97.5)), 2), "BLEU": round(bleu, 2),
                       "phrases avec mot anglais non traduit (%)": round(100 * nt / len(ids), 1),
                       "traductions manquantes": len(absents)})
        print(f"  {nom} : chrF++ {chrf:.2f}  BLEU {bleu:.2f}")
    # comparaisons appariees chrF++ (phrase par phrase, moyenne des chrF++ de phrase)
    par_phrase = {n: np.array([sacrebleu.sentence_chrf(h, [refs[i][1]], word_order=2).score
                               for h, i in zip(hs, ids)]) for n, hs in hyp.items()}
    comp, noms = [], list(par_phrase)
    for x in range(len(noms)):
        for y in range(x + 1, len(noms)):
            d = par_phrase[noms[x]] - par_phrase[noms[y]]
            b = d[tirages].mean(axis=1)
            p = max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / N_BOOT)
            comp.append({"A": noms[x], "B": noms[y], "chrF++ phrase A - B": round(float(d.mean()), 2),
                         "IC bas": round(float(np.percentile(b, 2.5)), 2),
                         "IC haut": round(float(np.percentile(b, 97.5)), 2), "p": round(p, 4),
                         "significatif (5 %)": bool(p < 0.05)})
    import pandas as pd
    with pd.ExcelWriter(D_RES / "scores_officiels.xlsx") as w:
        pd.DataFrame(lignes).to_excel(w, sheet_name="scores", index=False)
        pd.DataFrame(comp).to_excel(w, sheet_name="comparaisons", index=False)
        pd.DataFrame({"note": [f"{len(ids)} phrases du jeu de test validees a la main (statut = valide).",
                               "chrF++ = sacrebleu, word_order=2 ; IC 95 % bootstrap (300 tirages) sur les phrases.",
                               "Comparaisons : moyenne des chrF++ de phrase, bootstrap apparie (1000 tirages)."]}
                     ).to_excel(w, sheet_name="notes", index=False)
    print(f"-> {(D_RES / 'scores_officiels.xlsx').resolve()}")


def grille(a):
    lignes = jeu()[:a.n]
    sys_ = systemes(a)
    trads = {n: {r["id"]: str(r.get("traduction", "")) for r in lire_table(f)} for n, f in sys_.items()}
    rng = random.Random(GRAINE)
    lettres = "ABCDEFGH"[:len(sys_)]
    sortie, codes = [], {}
    for k, r in enumerate(lignes):
        noms = list(sys_)
        rng.shuffle(noms)
        codes[r["id"]] = dict(zip(lettres, noms))
        for lettre, nom in zip(lettres, noms):
            sortie.append({"id": r["id"], "anglais": r["anglais"], "code": lettre,
                           "traduction": trads[nom].get(r["id"], ""), "_b": k % 2 == 1})
    Path("grilles").mkdir(exist_ok=True)
    cols = ["id", "anglais", "code", "traduction", "fidelite_1_5", "naturel_1_5", "erreur_grave", "type_erreur",
            "remarque"]
    ecrire_xlsx(Path("grilles") / "grille_traduction.xlsx", sortie, cols, colonnes_arabes={"traduction"},
                listes={"fidelite_1_5": list("12345"), "naturel_1_5": list("12345"), "erreur_grave": ["oui", "non"],
                        "type_erreur": ["aucune", "objet_faux", "mot_non_traduit", "sens_perdu", "ajout",
                                        "arabe_standard", "accord", "autre"]},
                larges={"id": 7, "anglais": 45, "code": 6, "traduction": 48, "fidelite_1_5": 11,
                        "naturel_1_5": 11, "erreur_grave": 11, "type_erreur": 16, "remarque": 25},
                surligner=lambda x: x["_b"])
    (Path("grilles") / "codes_traduction.json").write_text(json.dumps(
        {"attention": "ne pas ouvrir avant la fin de la notation", "codes": codes}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"{len(lignes)} phrases x {len(sys_)} systemes ({', '.join(sys_)}) -> grilles/grille_traduction.xlsx")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systeme", action="append", help='"Nom=resultats_traduction\\traductions_X.xlsx"')
    sp = p.add_subparsers(dest="etape", required=True)
    sp.add_parser("lot-gemini")
    sp.add_parser("importer-gemini")
    sp.add_parser("scores")
    g = sp.add_parser("grille")
    g.add_argument("--n", type=int, default=100, help="nombre de phrases a noter (les premieres du jeu)")
    a = p.parse_args()
    {"lot-gemini": lot_gemini, "importer-gemini": importer_gemini, "scores": scores, "grille": grille}[a.etape](a)


if __name__ == "__main__":
    main()
