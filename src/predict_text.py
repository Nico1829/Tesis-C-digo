# src/predict_text.py
import sys, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline

# Cambia esta ruta a la carpeta ART de tu modelo entrenado
CKPT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "artifacts/beto_base_spanish_wwm_cased"

# Texto a clasificar
texto = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "Las mujeres deben quedarse en casa."

tok = AutoTokenizer.from_pretrained(CKPT)
model = AutoModelForSequenceClassification.from_pretrained(CKPT)

pipe = TextClassificationPipeline(
    model=model, tokenizer=tok,
    device=0 if torch.cuda.is_available() else -1, truncation=True
)

pred = pipe(texto)[0]
print(pred)
