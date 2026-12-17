"""Test du VRAI modele Terjman avant de lancer le serveur (sans telephone, sans Gemini).
Lancer avec le Python du serveur :
    C:\\VizWiz\\venv\\Scripts\\python.exe test_terjman_reel.py
Resultat ecrit dans test_terjman_reel_resultat.txt (a ouvrir dans le Bloc-notes : la console n'affiche pas l'arabe).
"""
import json
import sys
import time
from pathlib import Path

ICI = Path(__file__).parent
for module in ("torch", "transformers", "sentencepiece"):
    try:
        __import__(module)
    except ImportError:
        sys.exit(f"Module '{module}' absent de ce Python ({sys.executable}).\n"
                 f"Installer : \"{sys.executable}\" -m pip install {module} sacremoses")

from terjman_service import TerjmanTranslator  # noqa: E402

config = json.loads((ICI / "configuration.json").read_text(encoding="utf-8"))
dossier = config["paths"]["terjman"]
PHRASES = [
    "a can of food is on top of a table.",
    "a bottle of wine is on top of a table.",
    "a black remote control is on a white blanket",
    "a person ' s hand is holding something white.",
    "a blurry image of a white and black object",
    "a black screen with nothing else in the image.",
    "a white microwave with a red knob and a black screen",
    "a can of chicken soup is on a table.",
    "a computer monitor is displaying a window with a message",
    "a one dollar bill is on a black surface.",
]

debut = time.perf_counter()
t = TerjmanTranslator(dossier, "cpu")
lignes = [f"Modele : {t.name}", f"Dossier : {dossier}", f"Chargement : {time.perf_counter() - debut:.1f} s", ""]
t.translate("Warm up.")
temps = []
for p in PHRASES:
    d = t.translate(p)
    temps.append(t.last_seconds)
    doute = t.mots_anglais_restants(p, d)
    lignes += [f"EN : {p}", f"DA : {d}", f"     {t.last_seconds} s" + (f"   ALERTE mots non traduits : {doute}" if doute else ""), ""]
lignes.append(f"Temps moyen : {sum(temps) / len(temps):.2f} s par phrase")
sortie = ICI / "test_terjman_reel_resultat.txt"
sortie.write_text("\n".join(lignes), encoding="utf-8-sig")
print("\n".join(l for l in lignes if not l.startswith("DA :")))
print(f"\nTraductions dans : {sortie}")
