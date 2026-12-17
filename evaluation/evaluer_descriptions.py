"""Evaluation complete des modeles de description (BLIP, CNN-LSTM, distillation) sur la validation VizWiz.

Calcule, avec l'outil officiel COCO (pycocoevalcap) :
  - BLEU-1..4, METEOR (Java), ROUGE-L, CIDEr-D, SPICE (option --spice : Java + telechargement CoreNLP)
  - intervalles de confiance a 95 % par bootstrap sur les images (CIDEr, ROUGE-L ; pas METEOR, dont le score
    global est agrege par l'outil Java et n'est pas la moyenne des scores par image)
  - comparaisons appariees entre modeles (difference de CIDEr, IC 95 %, p bootstrap)
  - comportement : longueur, descriptions distinctes, diversite (distinct-1/2), vocabulaire,
    repetitions, phrases tronquees, detection des photos de mauvaise qualite (accord avec les references)

Usage (Python avec pandas, numpy, openpyxl, matplotlib, pycocoevalcap ; Java pour METEOR) :
    python evaluer_descriptions.py                         # chemins par defaut du PC (MODELES ci-dessous)
    python evaluer_descriptions.py --modele "Nom=chemin\\predictions_validation.csv" ...
Sorties dans resultats_descriptions/ : tableau Excel, JSON, figure PNG.
Les fichiers d'entree ne sont jamais modifies.
"""
import argparse
import ast
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(r"C:\VizWiz\resultats_entrainement")
MODELES = {
    "BLIP initial": RACINE / "BLIP" / "01_BLIP_STANDARD_SANS_BACKUP" / "predictions_validation.csv",
    "BLIP continuation": RACINE / "BLIP" / "01_BLIP_AMELIORE_5_Epoch" / "predictions_validation.csv",
    "CNN-LSTM (scratch)": RACINE / "CNN_LSTM" / "CNN_LSTM_REPRISE_50_11H" / "predictions_validation.csv",
    "CNN-LSTM distille": RACINE / "DISTILLATION" / "Reprise Finale" / "DISTILLATION_REPRISE_50" / "predictions_validation.csv",
}
GRAINE, N_BOOT = 2026, 1000
JEU = "validation"  # "validation" (interne) ou "test" (validation officielle VizWiz, jamais vue) ; option --jeu
QUALITE = re.compile(r"blurr|quality issue|too dark|out of focus|can ?not (tell|see|identify)|can't (tell|see)|"
                     r"unable to|not clear|unclear|nothing|black screen|white screen|too close|obscured|unrecogni")


# --------------------------------------------------------------------------- lecture
def charger(chemin):
    df = pd.read_csv(chemin)
    manque = {"image_id", "references", "prediction"} - set(df.columns)
    if manque:
        raise SystemExit(f"{chemin} : colonnes manquantes {sorted(manque)}")
    df["references"] = df["references"].map(lambda s: [str(r) for r in ast.literal_eval(s)])
    df["prediction"] = df["prediction"].fillna("").astype(str)
    if df["image_id"].duplicated().any():
        raise SystemExit(f"{chemin} : image_id en double")
    return df.set_index("image_id").sort_index()


# --------------------------------------------------------------------------- tokenisation
def java_ok():
    return shutil.which("java") is not None


def tokeniser(gts, res):
    """Tokeniseur PTB officiel si Java est present, sinon tokenisation simple (documentee dans le rapport)."""
    if java_ok():
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
        t = PTBTokenizer()
        return (t.tokenize({k: [{"caption": c} for c in v] for k, v in gts.items()}),
                t.tokenize({k: [{"caption": c} for c in v] for k, v in res.items()}), "PTBTokenizer (officiel COCO)")

    def simple(s):
        return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower()))
    return ({k: [simple(c) for c in v] for k, v in gts.items()},
            {k: [simple(c) for c in v] for k, v in res.items()}, "simple (Java absent)")


# --------------------------------------------------------------------------- metriques
def scores_coco(gts, res, spice):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    out, par_image = {}, {}
    b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    for i in range(4):
        out[f"BLEU-{i + 1}"] = b[i]
    r, rs = Rouge().compute_score(gts, res)
    out["ROUGE-L"], par_image["ROUGE-L"] = r, np.asarray(rs, float)
    c, cs = Cider().compute_score(gts, res)
    out["CIDEr"], par_image["CIDEr"] = c, np.asarray(cs, float)
    if java_ok():
        try:
            from pycocoevalcap.meteor.meteor import Meteor
            m, ms = Meteor().compute_score(gts, res)
            out["METEOR"], par_image["METEOR"] = m, np.asarray(ms, float)
        except Exception as exc:  # noqa: BLE001
            print(f"  METEOR impossible : {exc}")
    if spice:
        try:
            from pycocoevalcap.spice.spice import Spice
            s, ss = Spice().compute_score(gts, res)
            out["SPICE"] = s
            par_image["SPICE"] = np.asarray([x["All"]["f"] for x in ss], float)
        except Exception as exc:  # noqa: BLE001
            print(f"  SPICE impossible (Java + telechargement Stanford CoreNLP necessaires) : {exc}")
    return out, par_image


def ic_bootstrap(valeurs, rng):
    n = len(valeurs)
    moy = valeurs[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
    return float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


def comportement(df):
    preds = df["prediction"].str.lower().str.strip()
    mots = preds.str.findall(r"[a-z0-9']+")
    tous = [w for m in mots for w in m]
    bi = [tuple(m[i:i + 2]) for m in mots for i in range(len(m) - 1)]

    def repete(m):
        t = [tuple(m[i:i + 3]) for i in range(len(m) - 2)]
        return len(t) != len(set(t))

    # Les references filtrees du projet mentionnent rarement la qualite : signal = au moins 1 annotateur sur 5.
    ref_qual = df["references"].map(lambda rs: sum(bool(QUALITE.search(r.lower())) for r in rs) >= 1)
    pred_qual = preds.map(lambda p: bool(QUALITE.search(p)))
    vp = int((ref_qual & pred_qual).sum())
    precision = vp / max(1, int(pred_qual.sum()))
    rappel = vp / max(1, int(ref_qual.sum()))
    return {
        "longueur moyenne (mots)": float(mots.map(len).mean()),
        "descriptions distinctes": int(preds.nunique()),
        "descriptions distinctes (%)": 100 * preds.nunique() / len(preds),
        "distinct-1": len(set(tous)) / max(1, len(tous)),
        "distinct-2": len(set(bi)) / max(1, len(bi)),
        "vocabulaire utilise (mots)": len(set(tous)),
        "phrases avec trigramme repete (%)": 100 * float(mots.map(repete).mean()),
        "phrases tronquees >= 30 mots (%)": 100 * float((mots.map(len) >= 30).mean()),
        "photos signalees par >=1 reference (n)": int(ref_qual.sum()),
        "qualite signalee : precision (%)": 100 * precision,
        "qualite signalee : rappel (%)": 100 * rappel,
        "qualite signalee : F1 (%)": 100 * (2 * precision * rappel / max(1e-9, precision + rappel)),
    }


# --------------------------------------------------------------------------- figure
def figure(tab, dossier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    noms = list(tab.index)
    cid = tab["CIDEr"].values
    err = np.vstack([cid - tab["CIDEr IC bas"].values, tab["CIDEr IC haut"].values - cid])
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    y = np.arange(len(noms))[::-1]
    ax.errorbar(cid, y, xerr=err, fmt="o", color="#2a6fdb", ecolor="#2a6fdb", elinewidth=2, capsize=4, markersize=8)
    for yi, v, hi in zip(y, cid, tab["CIDEr IC haut"].values):
        ax.text(hi + 0.012, yi, f"{v:.3f}", va="center", fontsize=9, color="#222")
    ax.set_yticks(y, noms)
    ax.set_xlabel(f"CIDEr-D (point = score sur toutes les images, barre = IC 95 % bootstrap)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#ececec"); ax.set_axisbelow(True)
    ax.tick_params(colors="#444", labelsize=9)
    ax.set_xlim(0, float(tab["CIDEr IC haut"].max()) + 0.09)
    ax.set_ylim(-0.6, len(noms) - 0.4)
    ax.set_title(f"CIDEr-D par modele ({JEU}, IC 95 %)", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(dossier / "figure_cider_ic95.png")
    plt.close(fig)


# --------------------------------------------------------------------------- principal
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", action="append", help='"Nom=chemin\\predictions_validation.csv" (repetable)')
    p.add_argument("--spice", action="store_true", help="tenter SPICE (lent, Java + telechargement CoreNLP)")
    p.add_argument("--sortie", default="resultats_descriptions")
    p.add_argument("--jeu", choices=["validation", "test"], default="validation",
                   help="test = validation officielle VizWiz (images jamais vues), pour les notes et le titre")
    a = p.parse_args()
    global JEU
    JEU = a.jeu

    modeles = dict(x.split("=", 1) for x in a.modele) if a.modele else {k: str(v) for k, v in MODELES.items()}
    presents = {k: Path(v) for k, v in modeles.items() if Path(v).is_file()}
    for k in modeles:
        if k not in presents:
            print(f"ABSENT (ignore) : {k} -> {modeles[k]}")
    if not presents:
        sys.exit("Aucun fichier de predictions trouve.")

    donnees = {k: charger(v) for k, v in presents.items()}
    ids = sorted(set.intersection(*(set(d.index) for d in donnees.values())))
    ref0 = next(iter(donnees.values()))
    for k, d in donnees.items():
        if len(d) != len(ids) or (d.loc[ids, "references"] != ref0.loc[ids, "references"]).any():
            sys.exit(f"{k} : images ou references differentes des autres modeles -> comparaison invalide.")
    print(f"{len(presents)} modeles, {len(ids)} images communes, memes references : OK")

    rng = np.random.default_rng(GRAINE)
    lignes, comport, par_image_tous, tokeniseur = {}, {}, {}, ""
    for nom, d in donnees.items():
        t0 = time.perf_counter()
        d = d.loc[ids]
        gts = {i: list(d.at[i, "references"]) for i in ids}
        res = {i: [d.at[i, "prediction"]] for i in ids}
        gts_t, res_t, tokeniseur = tokeniser(gts, res)
        sc, pi = scores_coco(gts_t, res_t, a.spice)
        for m, v in pi.items():
            if m in ("CIDEr", "ROUGE-L"):  # score global = moyenne des scores par image : IC bootstrap valide
                sc[f"{m} IC bas"], sc[f"{m} IC haut"] = ic_bootstrap(v, rng)
        lignes[nom], par_image_tous[nom] = sc, pi
        comport[nom] = comportement(d)
        print(f"  {nom} : CIDEr {sc['CIDEr']:.4f}  BLEU-4 {sc['BLEU-4']:.4f}  ROUGE-L {sc['ROUGE-L']:.4f}"
              + (f"  METEOR {sc['METEOR']:.4f}" if "METEOR" in sc else "") + f"  ({time.perf_counter() - t0:.0f} s)")

    tab = pd.DataFrame(lignes).T
    ordre = [c for c in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "SPICE"] if c in tab]
    ic = [c for c in tab.columns if "IC" in c]
    tab = tab[ordre + ic]
    comp = pd.DataFrame(comport).T

    # comparaisons appariees (memes images reechantillonnees pour les deux modeles)
    paires = []
    noms = list(par_image_tous)
    n = len(ids)
    tirages = np.random.default_rng(GRAINE + 1).integers(0, n, size=(N_BOOT, n))
    for i in range(len(noms)):
        for j in range(i + 1, len(noms)):
            a_, b_ = par_image_tous[noms[i]]["CIDEr"], par_image_tous[noms[j]]["CIDEr"]
            diff = a_ - b_
            boot = diff[tirages].mean(axis=1)
            p_val = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
            paires.append({"modele A": noms[i], "modele B": noms[j], "CIDEr A - B": diff.mean(),
                           "IC 95 % bas": np.percentile(boot, 2.5), "IC 95 % haut": np.percentile(boot, 97.5),
                           "p (bootstrap)": max(p_val, 1 / N_BOOT),
                           "difference significative (5 %)": bool(p_val < 0.05)})
    paires = pd.DataFrame(paires)

    dossier = Path(a.sortie)
    dossier.mkdir(exist_ok=True)
    notes = pd.DataFrame({"information": [
        (f"Images : {n} (validation interne VizWiz, meme decoupage et memes 5 references pour tous les modeles)" if JEU == "validation" else
         f"Images : {n} (TEST INDEPENDANT = validation officielle VizWiz, jamais utilisee pour entrainer ni choisir les checkpoints ; memes references filtrees pour tous les modeles)"),
        f"Tokenisation : {tokeniseur}",
        "Outil : pycocoevalcap (implementation officielle COCO) ; CIDEr = CIDEr-D",
        f"IC 95 % : bootstrap sur les images, {N_BOOT} tirages, graine {GRAINE}",
        ("Les meilleurs checkpoints ont ete choisis sur cette meme validation : scores legerement optimistes." if JEU == "validation" else
         "Checkpoints choisis AVANT ce test, sur la validation interne : scores sans biais de selection."),
        "Signalement qualite : photo comptee 'mauvaise qualite' si au moins 1 reference sur 5 le dit (mots-cles flou/sombre/illisible...). Signal faible : les references filtrees du projet en contiennent peu.",
        "Les valeurs BLEU peuvent differer de celles des notebooks d'entrainement (tokenisation differente).",
    ]})
    with pd.ExcelWriter(dossier / "resultats_descriptions.xlsx") as w:
        tab.round(4).to_excel(w, sheet_name="metriques")
        comp.round(3).to_excel(w, sheet_name="comportement")
        paires.round(4).to_excel(w, sheet_name="comparaisons_CIDEr", index=False)
        notes.to_excel(w, sheet_name="notes", index=False)
    json.dump({"metriques": tab.round(5).to_dict(orient="index"), "comportement": comp.round(4).to_dict(orient="index"),
               "comparaisons": paires.round(5).to_dict(orient="records"), "notes": notes["information"].tolist()},
              open(dossier / "resultats_descriptions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    figure(tab, dossier)
    print(f"\nResultats : {dossier.resolve()}")
    print(tab[ordre].round(4).to_string())


if __name__ == "__main__":
    main()
