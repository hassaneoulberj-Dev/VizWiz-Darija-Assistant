import base64, time
from pathlib import Path
from google import genai

MODELES = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
TEXTES = {"darija": "لاب توب محلول محطوط فوق الطبلة.", "english": "A laptop computer is open and on a table."}
client = genai.Client(http_options={"api_version": "v1beta", "timeout": 60000, "retry_options": {"attempts": 1}})
dossier = Path(__file__).parent
for m in MODELES:
    for langue, texte in TEXTES.items():
        debut = time.time()
        try:
            r = client.interactions.create(
                model=m,
                input=[{"type": "user_input", "content": [{"type": "text", "text": texte}]}],
                response_format={"type": "audio"},
                generation_config={"speech_config": [{"voice": "Kore"}]},
            )
            data = base64.b64decode(r.output_audio.data)
            nom = dossier / f"voix_{m}_{langue}.wav"
            nom.write_bytes(data)
            print(f"{m:28} {langue:8} OK      {time.time() - debut:4.1f}s  {len(data)} octets -> {nom.name}")
        except Exception as e:
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            print(f"{m:28} {langue:8} ERREUR {code}  {time.time() - debut:4.1f}s")
