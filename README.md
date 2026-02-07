# 🎭 API d'Analyse de Sentiment

API REST pour l'analyse de sentiment en français utilisant CamemBERT.

## 📊 Métriques du Modèle

- **Macro-F1**: 0.697
- **Accuracy**: 0.696
- **Macro-Recall**: 0.701

## 🔗 Endpoints

### `GET /`
Page d'accueil avec informations sur l'API

### `POST /predict`
Analyser le sentiment d'un texte

**Request:**
```json
{
  "text": "Ce film est excellent!"
}
```

**Response:**
```json
{
  "text": "Ce film est excellent!",
  "sentiment": "Positif",
  "confidence": 0.8523,
  "probabilities": {
    "Négatif": 0.0234,
    "Neutre": 0.1243,
    "Positif": 0.8523
  }
}
```

### `GET /health`
Vérifier l'état de l'API

### `GET /docs`
Documentation interactive Swagger

## 🚀 Utilisation

### Python
```python
import requests

url = "https://votre-api.onrender.com/predict"
data = {"text": "J'adore ce produit!"}
response = requests.post(url, json=data)
print(response.json())
```

### cURL
```bash
curl -X POST "https://votre-api.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "C'est vraiment nul"}'
```

## 📝 Classes de Sentiment

- **0**: Négatif
- **1**: Neutre  
- **2**: Positif

## 🛠️ Technologies

- FastAPI
- PyTorch
- Transformers (CamemBERT)
- Uvicorn
