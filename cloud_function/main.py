import functions_framework
import base64
import json
import os
import re
import requests
from google import genai
from google.genai import types

PROMPT = """Analiza esta imagen de nevera o ingredientes.
Devuelve SOLO un JSON válido con este formato exacto:
{
  "alimentos": ["ingrediente1", "ingrediente2"],
  "recetas": ["receta1", "receta2", "receta3", "receta4", "receta5"]
}
- alimentos: ingredientes individuales visibles
- recetas: 5 recetas posibles con esos ingredientes
- Sin texto adicional fuera del JSON."""

@functions_framework.http
def detect_ingredients(request):
    if request.method == "OPTIONS":
        headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST",
            "Access-Control-Allow-Headers": "Content-Type",
        }
        return ("", 204, headers)

    headers = {"Access-Control-Allow-Origin": "*"}

    try:
        data = request.get_json()
        
        # Acepta image_base64 o image_url
        image_bytes = None
        mime_type = "image/jpeg"
        
        if data.get("image_base64") or data.get("image"):
            b64 = data.get("image_base64") or data.get("image")
            # Limpia el header si viene con data:image/jpeg;base64,...
            if "," in b64:
                b64 = b64.split(",")[1]
            image_bytes = base64.b64decode(b64)
        elif data.get("image_url"):
            resp = requests.get(data["image_url"])
            image_bytes = resp.content
            ct = resp.headers.get("content-type", "image/jpeg")
            mime_type = ct.split(";")[0]
        else:
            return (json.dumps({"error": "No image provided"}), 400, headers)

        api_key = os.environ.get("GOOGLE_API_KEY")
        client = genai.Client(api_key=api_key)
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                PROMPT
            ]
        )

        raw = response.text.strip()
        clean = re.sub(r"```(?:json)?|```", "", raw).strip()
        result = json.loads(clean)
        return (json.dumps(result, ensure_ascii=False), 200, headers)

    except Exception as e:
        return (json.dumps({"error": str(e)}), 500, headers)
