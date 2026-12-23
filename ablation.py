"""Ablation: does our trained model beat just asking the LLM?
Both are scored on the held-out test set they've never seen."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import anthropic
from dotenv import load_dotenv
from sentiment import classify_sentiment   # YOUR trained model

load_dotenv()
client = anthropic.Anthropic()

# Rebuild the EXACT same test split from Phase 6 (same seed = same rows).
URL = "https://raw.githubusercontent.com/isaaccs/sentiment-analysis-for-financial-news/master/all-data.csv"
df = pd.read_csv(URL, encoding="latin-1", names=["sentiment", "sentence"])
df["label"] = df["sentiment"].map({"negative": 0, "neutral": 1, "positive": 2})
train_val, test = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)

# Use a 150-row sample so the LLM calls stay cheap and fast.
sample = test.sample(150, random_state=42)
labels = {"negative": 0, "neutral": 1, "positive": 2}


def ask_llm(sentence: str) -> int:
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=5,
        system="Classify the financial sentence as exactly one word: "
               "positive, negative, or neutral. Reply with only that word.",
        messages=[{"role": "user", "content": sentence}],
    )
    word = msg.content[0].text.strip().lower()
    return labels.get(word, 1)   # default to neutral if it says something odd


print(f"Scoring {len(sample)} test sentences with both methods...\n")

your_preds, llm_preds, truth = [], [], []
for _, row in sample.iterrows():
    truth.append(row["label"])
    your_preds.append(labels[classify_sentiment(row["sentence"])["label"]])
    llm_preds.append(ask_llm(row["sentence"]))

your_f1 = f1_score(truth, your_preds, average="macro")
llm_f1 = f1_score(truth, llm_preds, average="macro")

print(f"Your trained model  — macro-F1: {your_f1:.3f}")
print(f"General LLM (Haiku)  — macro-F1: {llm_f1:.3f}")
print("\nWinner:", "Your model!" if your_f1 > llm_f1 else "The LLM.")
