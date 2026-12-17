"""Lecture / ecriture des tableaux du projet traduction (Excel .xlsx ou CSV).

- .xlsx  : s'ouvre directement en colonnes dans Excel (recommande pour tout ce qui se relit a la main).
- .csv   : separateur detecte automatiquement (virgule, point-virgule ou tabulation), car un Excel
           en francais enregistre les CSV avec des points-virgules.
Necessite : pip install openpyxl
"""
import csv
from pathlib import Path

LISTE_STATUTS = ["valide", "a_relire", "a_decider", "a_discuter"]


def lire_table(chemin):
    chemin = Path(chemin)
    if chemin.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        ws = load_workbook(chemin, read_only=True, data_only=True).worksheets[0]
        lignes = list(ws.iter_rows(values_only=True))
        if not lignes:
            return []
        entetes = [str(h).strip() if h is not None else "" for h in lignes[0]]
        resultat = []
        for ligne in lignes[1:]:
            if ligne is None or all(v is None or str(v).strip() == "" for v in ligne):
                continue
            resultat.append({h: ("" if v is None else str(v).strip()) for h, v in zip(entetes, ligne) if h})
        return resultat
    texte = chemin.read_text(encoding="utf-8-sig")
    try:
        dialecte = csv.Sniffer().sniff(texte.splitlines()[0], delimiters=",;\t")
    except csv.Error:
        dialecte = csv.excel
    return list(csv.DictReader(texte.splitlines(), dialect=dialecte))


def ecrire_xlsx(chemin, lignes, colonnes, colonnes_arabes=(), larges=None, surligner=None, listes=None):
    """Ecrit un .xlsx lisible : en-tete fige, filtres, largeurs, arabe aligne a droite,
    liste deroulante sur la colonne 'statut', lignes surlignees si surligner(ligne) est vrai."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    larges = larges or {}
    wb = Workbook()
    ws = wb.active
    ws.title = "donnees"
    ws.append(colonnes)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(vertical="center", wrap_text=True)
    jaune = PatternFill("solid", fgColor="FFF2CC")
    for ligne in lignes:
        ws.append([ligne.get(c, "") for c in colonnes])
        if surligner and surligner(ligne):
            for c in ws[ws.max_row]:
                c.fill = jaune
    for i, nom in enumerate(colonnes, 1):
        lettre = get_column_letter(i)
        ws.column_dimensions[lettre].width = larges.get(nom, 18)
        if nom in colonnes_arabes:
            for c in ws[lettre][1:]:
                c.alignment = Alignment(horizontal="right", vertical="center", wrap_text=True,
                                        readingOrder=2)
        else:
            for c in ws[lettre][1:]:
                c.alignment = Alignment(vertical="center", wrap_text=True)
    for nom, options in (listes or {}).items():
        if nom in colonnes and lignes:
            lettre = get_column_letter(colonnes.index(nom) + 1)
            dv_l = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
            ws.add_data_validation(dv_l)
            dv_l.add(f"{lettre}2:{lettre}{len(lignes) + 1}")
    if "statut" in colonnes and lignes and "statut" not in (listes or {}):
        lettre = get_column_letter(colonnes.index("statut") + 1)
        dv = DataValidation(type="list", formula1='"' + ",".join(LISTE_STATUTS) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{lettre}2:{lettre}{len(lignes) + 1}")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    tmp = Path(str(chemin) + ".tmp.xlsx")
    wb.save(tmp)
    tmp.replace(chemin)
