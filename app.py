from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="Sentiment Analysis API")

# Configuration
model_name = "camembert-base"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("Chargement du modèle...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
model.to(device)
model.eval()
print("Modèle chargé avec succès!")

class SentimentRequest(BaseModel):
    text: str

@app.get("/")
async def root():
    return {
        "message": "API d'analyse de sentiment opérationnelle",
        "version": "1.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.post("/predict")
async def predict(request: SentimentRequest):
    inputs = tokenizer(
        request.text, 
        return_tensors="pt", 
        truncation=True, 
        padding=True, 
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence, prediction = torch.max(probs, dim=1)

    labels = {0: "Négatif", 1: "Neutre", 2: "Positif"}

    return {
        "text": request.text,
        "sentiment": labels[prediction.item()],
        "confidence": round(float(confidence.item()), 4),
        "probabilities": {
            labels[i]: round(float(probs[0][i].item()), 4)
            for i in range(3)
        }
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy", 
        "device": str(device),
        "model": model_name
    }
