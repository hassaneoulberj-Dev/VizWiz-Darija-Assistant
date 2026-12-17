"""Serveur VizWiz V3 : description locale (BLIP / CNN-LSTM / distillation), traduction darija locale
(Terjman fine-tuné) et voix Gemini TTS. Protocole HTTP identique à la V2 : l'APK actuel reste compatible."""
from __future__ import annotations

import argparse
import hmac
import io
import json
import os
from pathlib import Path
import secrets
import socket
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from darija import TranslationError
from gemini_service import GeminiService
from terjman_service import TerjmanGeminiService, TerjmanTranslator

MAX_UPLOAD = 20 * 1024 * 1024


class BlipEngine:
    def __init__(self, model_dir: Path, device: str = "auto"):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import BlipProcessor, BlipForConditionalGeneration

        self.torch = torch
        model_dir = model_dir.resolve()
        if (model_dir / "best_blip").is_dir():
            model_dir = model_dir / "best_blip"
        for name in ("config.json", "model.safetensors", "tokenizer_config.json"):
            if not (model_dir / name).is_file():
                raise FileNotFoundError(f"Modèle BLIP incomplet : {model_dir / name}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponible. Choisir --device cpu ou auto.")
        self.device = device
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.processor = BlipProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = BlipForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True
        ).to(device).eval().requires_grad_(False)
        self.model_name = "BLIP VizWiz fine-tuné"
        done = model_dir / "DONE.json"
        if done.is_file():
            epoch = json.loads(done.read_text(encoding="utf-8")).get("epoch", "?")
            self.model_name = f"BLIP VizWiz fine-tuné — epoch {epoch}"

    def caption(self, image):
        torch = self.torch
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        # Décodage explicite, identique à celui utilisé pour les pseudo-légendes.
        # FP32 : pas de quantification ni de modification des poids.
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=39,
                min_length=0, repetition_penalty=1.0, no_repeat_ngram_size=0,
            )
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def decode_image(payload: bytes):
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as source:
                if source.format not in ("JPEG", "PNG", "WEBP"):
                    raise ValueError("Format non pris en charge. Choisir JPEG, PNG ou WebP.")
                if source.width * source.height > 50_000_000:
                    raise ValueError("Image trop grande (maximum 50 mégapixels).")
                source.load()
                return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Image illisible ou trop grande. Reprendre une photo.") from exc


class CaptionServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, engine, token, translator=None):
        super().__init__(address, Handler)
        self.engine = engine
        self.token = token
        self.inference_lock = threading.Lock()
        self.translator = translator


class Handler(BaseHTTPRequestHandler):
    server_version = "VizWiz/1.0"

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, fmt, *args):
        # Ne jamais journaliser images, descriptions, en-têtes ni code d'accès.
        pass

    def reply(self, code, data):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        self.close_connection = True

    def authenticated(self):
        supplied = self.headers.get("X-API-Key", "")
        valid = hmac.compare_digest(supplied.encode(), self.server.token.encode())
        if not valid:
            self.reply(401, {"error": "Code de connexion incorrect. Recopier celui affiché sur le PC."})
        return valid

    def do_GET(self):
        if not self.authenticated():
            return
        if self.path != "/health":
            self.reply(404, {"error": "Adresse inconnue."})
            return
        translation = self.server.translator.status() if self.server.translator else {'ready':False,'message':'Module darija absent.'}
        self.reply(200, {"ready": True, "model": self.server.engine.model_name,
                         "device": self.server.engine.device, "language": "en", "translation":translation})

    def do_POST(self):
        if not self.authenticated():
            return
        if self.path == '/translate':
            self.translate_only()
            return
        if self.path != "/caption":
            self.reply(404, {"error": "Adresse inconnue."})
            return
        if self.headers.get("Transfer-Encoding"):
            self.reply(400, {"error": "Un envoi avec Content-Length est nécessaire."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_UPLOAD:
            self.reply(413, {"error": "Image vide ou supérieure à 20 Mo."})
            return
        if not self.headers.get("Content-Type", "").split(";")[0].startswith("image/"):
            self.reply(415, {"error": "Envoyer directement les octets d'une image."})
            return
        if not self.server.inference_lock.acquire(blocking=False):
            self.reply(503, {"error": "Le PC analyse déjà une image. Réessayer dans quelques instants."})
            return
        try:
            try:
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise ValueError("Envoi de l'image incomplet.")
                image = decode_image(payload)
            except (ValueError, TimeoutError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            started = time.perf_counter()
            try:
                caption = self.server.engine.caption(image)
            finally:
                image.close()
            if not caption:
                raise RuntimeError("Description vide.")
            result = {"caption": caption, "language": "en",
                      "seconds": round(time.perf_counter() - started, 2),
                      "model": self.server.engine.model_name}
            # L'anglais reste disponible, même si le traducteur échoue.
            if self.server.translator:
                try: result.update(self.server.translator.translate(caption))
                except TranslationError as exc: result.update(darija='',translation_error=str(exc))
            result["seconds"] = round(time.perf_counter() - started, 2)
            self.reply(200, result)
        except Exception as exc:
            print(f"Échec d'inférence : {type(exc).__name__}: {exc}", flush=True)
            self.reply(500, {"error": "Le modèle n'a pas pu décrire cette image. Consulter la fenêtre du serveur."})
        finally:
            self.server.inference_lock.release()

    def translate_only(self):
        try: length = int(self.headers.get('Content-Length','0'))
        except ValueError: length = 0
        if self.headers.get('Transfer-Encoding') or not 0 < length <= 8192:
            self.reply(400, {'error':'Envoyer une petite description JSON avec Content-Length.'});return
        if self.headers.get('Content-Type','').split(';')[0] != 'application/json':
            self.reply(415, {'error':'Content-Type application/json requis.'});return
        if not self.server.translator:
            self.reply(503, {'error':'Module de traduction absent.'});return
        if not self.server.inference_lock.acquire(blocking=False):
            self.reply(503, {'error':'Le PC traite déjà une demande.'});return
        try:
            raw=self.rfile.read(length)
            if len(raw)!=length:raise ValueError('Requête incomplète.')
            body=json.loads(raw)
            if not isinstance(body,dict):raise ValueError('Objet JSON attendu.')
            caption=body.get('caption','')
            if not isinstance(caption,str) or not caption.strip() or len(caption)>1500:
                raise ValueError('Description anglaise vide ou trop longue.')
            self.reply(200,dict(caption=caption,**self.server.translator.translate(caption)))
        except TranslationError as exc:self.reply(503,{'error':str(exc)})
        except (ValueError,UnicodeError,TimeoutError) as exc:self.reply(400,{'error':str(exc)})
        except Exception:self.reply(500,{'error':'Erreur de traduction locale.'})
        finally:self.server.inference_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument('--translation-model',default='gemini-4-hydrogen')
    parser.add_argument('--examples',type=Path,default=Path(__file__).with_name('examples_darija.csv'))
    parser.add_argument('--engine',choices=['blip','cnn_lstm','distillation'],default='blip')
    parser.add_argument('--translator', choices=['terjman', 'gemini'], default='terjman',
                        help="terjman = traduction locale (defaut) ; gemini = ancien comportement V2")
    parser.add_argument('--terjman-model', type=Path, default=None, help='dossier terjman_vizwiz')
    parser.add_argument('--terjman-device', choices=('auto', 'cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    print("Chargement de votre modèle local. Aucun téléchargement de poids…", flush=True)
    if args.engine == 'blip':
        engine = BlipEngine(args.model, args.device)
    else:
        # Import tardif : BLIP n'a pas besoin de student_engine.py.
        try:
            from student_engine import StudentEngine
        except ImportError as exc:
            raise SystemExit("Moteur '" + args.engine + "' indisponible : student_engine.py est absent du dossier server "
                             "ou ne s'importe pas (" + str(exc) + ").")
        engine = StudentEngine(args.model, args.device, args.engine)
    token = secrets.token_hex(6)
    if args.translator == 'terjman':
        if args.terjman_model is None:
            raise SystemExit("--terjman-model manquant : indiquer le dossier terjman_vizwiz (paths.terjman dans configuration.json).")
        print("Chargement du traducteur local Terjman…", flush=True)
        debut = time.perf_counter()
        local = TerjmanTranslator(args.terjman_model, args.terjman_device)
        essai = local.translate('A bottle of water is on a wooden table.')
        print(f"Traducteur prêt en {time.perf_counter() - debut:.1f} s | essai : {essai} ({local.last_seconds} s)", flush=True)
        translator = TerjmanGeminiService(args.examples, local, model=args.translation_model)
    else:
        translator = GeminiService(args.examples, model=args.translation_model)
    server = CaptionServer((args.host, args.port), engine, token,translator)
    print('Darija : '+translator.status()['message'],flush=True)
    print(f"\nModèle prêt : {engine.model_name} | calcul : {engine.device}", flush=True)
    print(f"CODE DE CONNEXION : {token}", flush=True)
    print(f"PORT : {args.port}", flush=True)
    try:
        addresses = sorted({item[4][0] for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
        for address in addresses:
            if not address.startswith("127."):
                print(f"Adresse possible pour le téléphone : http://{address}:{args.port}", flush=True)
    except OSError:
        pass
    print("Même réseau Wi-Fi privé. Garder cette fenêtre ouverte. Ctrl+C pour arrêter.", flush=True)
    print("Les photos reçues restent en mémoire et ne sont pas enregistrées sur le PC.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
