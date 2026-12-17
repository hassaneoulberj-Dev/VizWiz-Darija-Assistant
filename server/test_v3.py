"""Tests du serveur V3 sans GPU, sans poids et sans cle Gemini (traducteur et Gemini simules).
Lancer :  python test_v3.py
"""
import base64
import io
import json
import struct
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace as NS

from PIL import Image

from darija import TranslationError
from server import CaptionServer
from terjman_service import TerjmanGeminiService, TerjmanTranslator, nettoyer

EXEMPLES = Path(__file__).with_name("examples_darija.csv")


def wav():
    data = b"\x00\x00" * 800
    entete = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", len(data))
    return base64.b64encode(entete + data).decode()


class ClientTTS:
    """Faux client Gemini : chaque audio prend 0,5 s ; peut echouer pour une langue."""
    def __init__(self, echec_darija=False):
        self.interactions = self
        self.appels = []
        self.echec_darija = echec_darija

    def create(self, model, input, **kw):
        texte = input[0]["content"][0]["text"]
        self.appels.append((model, texte))
        time.sleep(0.5)
        if self.echec_darija and any("؀" <= c <= "ۿ" for c in texte):
            e = Exception("surcharge"); e.code = 503; raise e
        return NS(output_audio=NS(data=wav()))


class FauxTraducteur:
    name = "faux-terjman"
    last_seconds = 0.01
    mots_anglais_restants = staticmethod(TerjmanTranslator.mots_anglais_restants)
    def __init__(self, echoue=False, sortie="كاينة قرعة ديال الما فوق طبلة ديال الخشب."):
        self.echoue, self.sortie, self.recu = echoue, sortie, []
    def translate(self, caption):
        self.recu.append(caption)
        if self.echoue:
            raise TranslationError("echec simule")
        return self.sortie


class FauxMoteur:
    model_name, device = "faux-blip", "cpu"
    def caption(self, image):
        return "a bottle of water on a wooden table"


class Service(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def service(self, traducteur, client):
        return TerjmanGeminiService(EXEMPLES, traducteur, client=client, cache=self.tmp.name)

    def test_traduction_locale_et_deux_audios_en_parallele(self):
        client = ClientTTS()
        s = self.service(FauxTraducteur(), client)
        debut = time.perf_counter()
        r = s.translate("a bottle of water on a wooden table")
        duree = time.perf_counter() - debut
        self.assertTrue(r["darija"].startswith("كاينة"))
        self.assertTrue(r["audio_en"] and r["audio_darija"])
        self.assertEqual(r["audio_error"], "")
        self.assertEqual(r["translation_model"], "faux-terjman")
        self.assertLess(duree, 0.9, "les deux audios doivent etre generes en parallele")
        self.assertEqual(len(client.appels), 2, "aucun appel Gemini pour la traduction")

    def test_cache_audio(self):
        client = ClientTTS()
        s = self.service(FauxTraducteur(), client)
        s.translate("a cup"); s.translate("a cup")
        self.assertEqual(len(client.appels), 2)

    def test_sans_cle_texte_quand_meme(self):
        s = self.service(FauxTraducteur(), None)
        s.client = None
        r = s.translate("a cup")
        self.assertTrue(r["darija"])
        self.assertIn("Cle Gemini absente", r["audio_error"])

    def test_echec_traduction_garde_audio_anglais(self):
        s = self.service(FauxTraducteur(echoue=True), ClientTTS())
        r = s.translate("a cup")
        self.assertEqual(r["darija"], "")
        self.assertIn("echec simule", r["translation_error"])
        self.assertTrue(r["audio_en"])
        self.assertEqual(r["audio_darija"], "")

    def test_echec_voix_darija_seulement(self):
        s = self.service(FauxTraducteur(), ClientTTS(echec_darija=True))
        r = s.translate("a cup")
        self.assertTrue(r["audio_en"]); self.assertEqual(r["audio_darija"], "")
        self.assertIn("darija", r["audio_error"])

    def test_alerte_mot_non_traduit(self):
        s = self.service(FauxTraducteur(sortie="ميكروويف بيض فيه knob حمر."), ClientTTS())
        r = s.translate("A white microwave with a red knob.")
        self.assertIn("knob", r.get("translation_warning", ""))

    def test_marque_pas_alertee(self):
        s = self.service(FauxTraducteur(sortie="حكة ديال coors light فوق طبلة."), ClientTTS())
        r = s.translate("A can of coors light is on a table.")
        self.assertNotIn("translation_warning", r)

    def test_nettoyage(self):
        self.assertEqual(nettoyer("a person ' s hand"), "A person's hand.")


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        svc = TerjmanGeminiService(EXEMPLES, FauxTraducteur(), client=ClientTTS(), cache=cls.tmp.name)
        cls.server = CaptionServer(("127.0.0.1", 0), FauxMoteur(), "code-test", svc)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True); cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        b = io.BytesIO(); Image.new("RGB", (64, 40), "blue").save(b, format="JPEG"); cls.image = b.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join(); cls.tmp.cleanup()

    def appel(self, chemin, data=None, ctype="image/jpeg"):
        req = urllib.request.Request(self.base + chemin, data=data,
                                     headers={"X-API-Key": "code-test", "Content-Type": ctype})
        try:
            rep = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as e:
            rep = e
        with rep:
            return rep.status, json.loads(rep.read())

    def test_health(self):
        code, corps = self.appel("/health")
        self.assertEqual(code, 200)
        self.assertEqual(corps["translation"]["translator"], "faux-terjman")

    def test_photo_complete(self):
        code, r = self.appel("/caption", self.image)
        self.assertEqual(code, 200)
        for champ in ("caption", "darija", "audio_en", "audio_darija", "audio_error", "translation_model", "seconds"):
            self.assertIn(champ, r)
        self.assertEqual(r["caption"], "a bottle of water on a wooden table")
        self.assertTrue(r["darija"])

    def test_translate_seul(self):
        code, r = self.appel("/translate", json.dumps({"caption": "a cup"}).encode(), "application/json")
        self.assertEqual(code, 200); self.assertTrue(r["darija"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
