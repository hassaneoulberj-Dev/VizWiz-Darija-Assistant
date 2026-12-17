"""Traduction anglais -> darija en local (Terjman fine-tune) + voix Gemini TTS.

- La traduction ne fait AUCUN appel reseau : modele charge une seule fois au demarrage.
- Les deux audios (anglais, darija) restent produits par Gemini TTS, en parallele.
- Sans cle Gemini : le texte darija est quand meme renvoye, seuls les audios manquent.
"""
import json
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from darija import TranslationError
from gemini_service import GeminiService, log_error


def nettoyer(t):
    """Meme nettoyage que pendant l'entrainement : 'person ' s' -> "person's", majuscule, point final."""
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


class TerjmanTranslator:
    """Traducteur Marian local. Charge sur CPU par defaut (BLIP garde le GPU s'il y en a un)."""

    FICHIERS = ("config.json", "model.safetensors", "source.spm", "target.spm", "vocab.json")

    def __init__(self, dossier, device="cpu", threads=None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()  # masque l'avertissement max_new_tokens / max_length a chaque phrase

        dossier = Path(dossier).resolve()
        manquants = [f for f in self.FICHIERS if not (dossier / f).is_file()]
        if manquants:
            raise FileNotFoundError(f"Modele Terjman incomplet dans {dossier} : il manque {', '.join(manquants)}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.device = device
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(str(self._dossier_tokenizer(dossier)), local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(dossier), local_files_only=True)
        self.model = self.model.float().to(device).eval().requires_grad_(False)
        self.name = "Terjman-Large fine-tune VizWiz (local)"
        rapport = dossier / "rapport_finetuning.json"
        if rapport.is_file():
            try:
                ep = json.loads(rapport.read_text(encoding="utf-8")).get("meilleure_epoque", {}).get("epoque")
                if ep:
                    self.name += f" — epoque {ep}"
            except (ValueError, OSError):
                pass
        self.last_seconds = 0.0

    @staticmethod
    def _dossier_tokenizer(dossier):
        """Sous Windows, sentencepiece ne sait pas ouvrir un chemin avec accents ('Modèle entranée').
        On copie alors les petits fichiers du tokenizer (~4 Mo) dans un dossier temporaire sans accents.
        Les poids (model.safetensors) restent lus a leur place d'origine."""
        if str(dossier).isascii():
            return dossier
        cible = Path(tempfile.gettempdir()) / "vizwiz_terjman_tokenizer"
        if not str(cible).isascii():
            cible = Path(os.environ.get("SystemDrive", "C:") + "\\") / "vizwiz_terjman_tokenizer"
        cible.mkdir(parents=True, exist_ok=True)
        for f in dossier.iterdir():
            if f.is_file() and (f.suffix == ".spm" or f.name in
                                ("vocab.json", "tokenizer_config.json", "special_tokens_map.json", "config.json")):
                shutil.copy2(f, cible / f.name)
        print(f"[Terjman] Chemin avec accents : tokenizer copie dans {cible}", flush=True)
        return cible

    def translate(self, caption):
        source = nettoyer(caption)
        if not source:
            raise TranslationError("Description anglaise vide.")
        debut = time.perf_counter()
        with self.torch.inference_mode():
            entree = self.tok(source, return_tensors="pt", truncation=True, max_length=128).to(self.device)
            sortie = self.model.generate(**entree, max_new_tokens=96, num_beams=1, no_repeat_ngram_size=3)
        texte = " ".join(self.tok.decode(sortie[0], skip_special_tokens=True).split())
        self.last_seconds = round(time.perf_counter() - debut, 2)
        arabe = len(re.findall(r"[ء-يٱ-ۓ]", texte))
        if arabe < 2:
            raise TranslationError("La traduction locale n'a pas produit de darija exploitable.")
        return texte

    # Mots anglais courants qui devraient toujours etre traduits (une marque, elle, reste en latin).
    MOTS_COURANTS = set("""a the of on in with and is are table bottle can box package bag jar container label
        knob button remote control wallet napkin napkins scissors phone screen computer laptop keyboard mouse
        shirt pants shoe shoes blanket carpet floor wall door window bed chair couch counter food soup coffee
        beans wine beer soda water milk paper book card white black red blue green yellow brown grey gray pink
        purple orange silver gold person hand holding wearing blurry image picture object""".split())

    @classmethod
    def mots_anglais_restants(cls, caption, darija):
        """Mots latins douteux dans la sortie : absents de l'anglais source, ou mots courants non traduits."""
        source = set(re.findall(r"[a-z0-9']+", caption.lower()))
        latins = re.findall(r"[A-Za-z][A-Za-z']{2,}", darija)
        return [w for w in latins if w.lower() not in source or w.lower() in cls.MOTS_COURANTS]


class TerjmanGeminiService(GeminiService):
    """Meme interface que GeminiService (status/translate) : server.py n'a presque rien a changer."""

    def __init__(self, examples, translator, **kwargs):
        super().__init__(examples, **kwargs)
        self.translator = translator

    def status(self):
        voix = ("voix Gemini prete (quotas verifies a l'appel)" if self.key_present
                else "cle GEMINI_API_KEY absente : pas d'audio")
        return {"ready": True, "translator": self.translator.name, "audio": self.key_present,
                "message": f"Traduction locale : {self.translator.name} | {voix}"}

    def text(self, caption):
        return self.translator.translate(caption)

    def translate(self, caption):
        result = {"darija": "", "audio_en": "", "audio_darija": "", "audio_error": "",
                  "translation_model": self.translator.name}
        try:
            result["darija"] = self.translator.translate(caption)
            result["translation_seconds"] = self.translator.last_seconds
            doute = self.translator.mots_anglais_restants(caption, result["darija"])
            if doute:
                result["translation_warning"] = "Mots non traduits : " + ", ".join(doute[:5])
        except Exception as exc:
            print(f"[Terjman] {type(exc).__name__} : {exc}", flush=True)
            result["translation_error"] = str(exc) if isinstance(exc, TranslationError) \
                else "Traduction locale impossible. Voir la fenetre du serveur."

        if not self.client:
            result["audio_error"] = "Cle Gemini absente : audios indisponibles (textes anglais et darija renvoyes)."
            return result

        taches = [("english", caption, "audio_en")]
        if result["darija"]:
            taches.append(("darija", result["darija"], "audio_darija"))
        debut = time.perf_counter()
        echecs = []
        with ThreadPoolExecutor(max_workers=len(taches)) as pool:   # anglais et darija en parallele
            futurs = {champ: (langue, pool.submit(self.audio, texte, langue)) for langue, texte, champ in taches}
            for champ, (langue, futur) in futurs.items():
                try:
                    result[champ] = futur.result()
                except Exception as exc:
                    log_error("voix-" + langue, exc)
                    echecs.append(langue + ": " + self.error(exc))
        result["audio_seconds"] = round(time.perf_counter() - debut, 2)
        result["audio_error"] = " | ".join(echecs)
        return result
