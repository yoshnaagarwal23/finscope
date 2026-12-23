"""Financial sentiment classifier — loads fine-tuned DistilBERT."""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "yoshagar23/finscope-sentiment"
_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
_model.eval()

LABELS = {0: "negative", 1: "neutral", 2: "positive"}


def classify_sentiment(text: str) -> dict:
    inputs = _tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = _model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    idx = int(probs.argmax())
    return {"label": LABELS[idx], "confidence": round(float(probs[idx]), 3)}


if __name__ == "__main__":
    tests = [
        "The company reported record profits and raised its dividend.",
        "Shares plunged after the firm slashed its earnings forecast.",
        "The board will meet next Tuesday to review the agenda.",
        "Today was a bad day."
    ]
    for t in tests:
        print(classify_sentiment(t), "<-", t)
