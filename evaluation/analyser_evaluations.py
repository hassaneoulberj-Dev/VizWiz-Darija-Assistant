"""Analyse les grilles d'evaluation humaine une fois remplies (descriptions, traduction, voix).

    python analyser_evaluations.py
    python analyser_evaluations.py --voix "mesures_systeme\\...\\grille_voix.xlsx" --voix "...autre grille_voix.xlsx"
Lit grilles/grille_descriptions.xlsx + codes_descriptions.json et grilles/grille_traduction.xlsx +
codes_traduction.json (les codes A/B/C sont decodes ici, apres la notation).
Produit grilles/resultats_humains.xlsx : pourcentages avec IC 95 % (Wilson), moyennes avec IC 95 % (bootstrap).
Une grille absente ou vide est simplement ignoree.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from tableaux import lire_table

D = Path("grilles")


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None, None)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    marge = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(100 * p, 1), round(100 * (centre - marge), 1), round(100 * (centre + marge), 1))


def moyenne_ic(valeurs, graine=2026):
    v = np.array(valeurs, float)
    if len(v) == 0:
        return (None, None, None)
    b = v[np.random.default_rng(graine).integers(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return (round(float(v.mean()), 2), round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2))


def proportion(lignes, col, oui="oui", exclure=("na", "")):
    vals = [str(r.get(col, "")).strip().lower() for r in lignes]
    vals = [v for v in vals if v not in exclure]
    return wilson(sum(v == oui for v in vals), len(vals)) + (len(vals),)


def notes(lignes, col, valides):
    return [int(r[col]) for r in lignes if str(r.get(col, "")).strip() in valides]


def decoder(grille, codes, cle):
    if not grille.is_file() or not codes.is_file():
        return None
    c = json.loads(codes.read_text(encoding="utf-8"))["codes"]
    lignes = lire_table(grille)
    par = {}
    for r in lignes:
        nom = c.get(str(r[cle]), {}).get(r["code"])
        if nom:
            par.setdefault(nom, []).append(r)
    return par


def descriptions():
    par = decoder(D / "grille_descriptions.xlsx", D / "codes_descriptions.json", "image_id")
    if not par:
        return None
    out = []
    for nom, L in par.items():
        notees = [r for r in L if str(r.get("objet_correct", "")).strip()]
        if not notees:
            continue
        o = proportion(notees, "objet_correct")
        h = proportion(notees, "hallucination")
        c = proportion(notees, "couleur_correcte")
        q = proportion(notees, "qualite_signalee")
        u = moyenne_ic(notes(notees, "utilite_1_3", {"1", "2", "3"}))
        u3 = wilson(sum(str(r.get("utilite_1_3", "")).strip() == "3" for r in notees), len(notees))
        out.append({"modele": nom, "images notees": len(notees),
                    "objet correct (%)": o[0], "IC bas": o[1], "IC haut": o[2],
                    "hallucination (%)": h[0], "IC bas ": h[1], "IC haut ": h[2],
                    "couleur correcte (%)": c[0], "n couleur": c[3],
                    "photo de mauvaise qualite signalee (%)": q[0], "n mauvaise qualite": q[3],
                    "utilite moyenne (1-3)": u[0], "utilite IC bas": u[1], "utilite IC haut": u[2],
                    "jugees utiles (note 3) (%)": u3[0]})
    return pd.DataFrame(out).sort_values("objet correct (%)", ascending=False) if out else None


def traductions():
    par = decoder(D / "grille_traduction.xlsx", D / "codes_traduction.json", "id")
    if not par:
        return None, None
    out, types = [], {}
    for nom, L in par.items():
        notees = [r for r in L if str(r.get("fidelite_1_5", "")).strip()]
        if not notees:
            continue
        f = moyenne_ic(notes(notees, "fidelite_1_5", set("12345")))
        n = moyenne_ic(notes(notees, "naturel_1_5", set("12345")))
        e = proportion(notees, "erreur_grave")
        out.append({"systeme": nom, "phrases notees": len(notees), "fidelite (1-5)": f[0], "fidelite IC bas": f[1],
                    "fidelite IC haut": f[2], "naturel (1-5)": n[0], "naturel IC bas": n[1], "naturel IC haut": n[2],
                    "erreur grave (%)": e[0], "erreur grave IC bas": e[1], "erreur grave IC haut": e[2]})
        types[nom] = Counter(str(r.get("type_erreur", "")).strip() or "non renseigne" for r in notees)
    return (pd.DataFrame(out) if out else None), (pd.DataFrame(types).fillna(0).astype(int) if types else None)


def voix(fichiers):
    lignes = []
    for f in fichiers:
        if Path(f).is_file():
            for r in lire_table(f):
                if str(r.get("intelligibilite_1_5", "")).strip():
                    r["source"] = str(Path(f).parent.name)
                    lignes.append(r)
    if not lignes:
        return None
    out = []
    for (src, langue) in sorted({(r["source"], r["langue"]) for r in lignes}):
        L = [r for r in lignes if r["source"] == src and r["langue"] == langue]
        i = moyenne_ic(notes(L, "intelligibilite_1_5", set("12345")))
        n = moyenne_ic(notes(L, "naturel_1_5", set("12345")))
        t = proportion(L, "texte_lu_en_entier")
        out.append({"session": src, "langue": langue, "audios notes": len(L), "intelligibilite (1-5)": i[0],
                    "IC bas": i[1], "IC haut": i[2], "naturel (1-5)": n[0], "texte lu en entier (%)": t[0]})
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--voix", action="append", default=[], help="grille_voix.xlsx remplie (repetable)")
    a = p.parse_args()
    if not a.voix:
        a.voix = [str(f) for f in Path("mesures_systeme").glob("*/grille_voix.*")]
    d = descriptions()
    t, types = traductions()
    v = voix(a.voix)
    D.mkdir(exist_ok=True)
    with pd.ExcelWriter(D / "resultats_humains.xlsx") as w:
        for nom, df in (("descriptions", d), ("traduction", t), ("types_erreurs_traduction", types), ("voix", v)):
            if df is not None:
                df.to_excel(w, sheet_name=nom, index=(nom == "types_erreurs_traduction"))
                print(f"\n== {nom}\n{df.to_string(index=(nom == 'types_erreurs_traduction'))}")
        pd.DataFrame({"note": ["Pourcentages : IC 95 % de Wilson. Moyennes : IC 95 % bootstrap (2000 tirages).",
                               "Notation en aveugle : codes A/B/C decodes apres la notation.",
                               "'na' (non applicable) exclu des pourcentages concernes."]}
                     ).to_excel(w, sheet_name="notes", index=False)
    if d is None and t is None and v is None:
        print("Aucune grille remplie trouvee (grilles/grille_descriptions.xlsx, grilles/grille_traduction.xlsx, "
              "mesures_systeme/*/grille_voix.xlsx).")
    print(f"\n-> {(D / 'resultats_humains.xlsx').resolve()}")


if __name__ == "__main__":
    main()
