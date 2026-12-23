# FinScope

FinScope is an AI agent that writes stock research briefings from real market data. You enter a ticker, and it looks up the company's numbers and recent news, then writes a balanced briefing that cites the figures it found.

A DistilBERT model I fine-tuned on financial news labels the sentiment of each headline. On a held-out sample, it beat a general-purpose LLM at that task: **0.839 vs 0.760 macro-F1**.

FinScope never gives a buy, sell or hold call. It lays out the facts and leaves the decision to you.

## How it works

```mermaid
flowchart LR
    A[Ticker] --> B[Claude agent]
    B -->|get_stock_info| C[yfinance: price, valuation, fundamentals]
    B -->|get_recent_news| D[yfinance: headlines]
    D --> E[Fine-tuned DistilBERT: sentiment labels]
    C --> B
    E --> B
    B --> F[Cited briefing in Streamlit]
```

1. The agent (Claude Haiku 4.5) decides which tools to call.
2. `get_stock_info` returns 15 fields, such as price, P/E, margins and free cash flow. `get_recent_news` returns up to five recent articles.
3. The sentiment model labels each headline positive, neutral or negative, with a confidence score.
4. The agent writes the briefing from those results. If a number is missing, it is told to say so instead of guessing.

## Results

| What was tested | Result |
|---|---|
| Sentiment model, held-out test set | 0.845 macro-F1, 85.7% accuracy |
| Sentiment model vs Claude Haiku 4.5, same 150 held-out sentences | **0.839** vs 0.760 macro-F1 |
| Briefing faithfulness, scored 1 to 5 by an LLM judge | 4.8 average |

The faithfulness test covers four tickers (AAPL, MSFT, KO and NKE), so treat it as a quick check rather than a benchmark. The same script also checks each briefing for buy or sell advice.

The model is on Hugging Face: [yoshagar23/finscope-sentiment](https://huggingface.co/yoshagar23/finscope-sentiment). I trained it in Google Colab on a [public financial news dataset](https://github.com/isaaccs/sentiment-analysis-for-financial-news).

## Run it yourself

You need Python 3 and an [Anthropic API key](https://console.anthropic.com/).

```bash
git clone https://github.com/yoshnaagarwal23/finscope.git
cd finscope
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=your-key-here" > .env
streamlit run app.py
```

The sentiment model downloads the first time you run an analysis, so that one takes longer.

To rerun the tests (both call the Anthropic API, which costs a small amount):

```bash
python ablation.py   # sentiment model vs the general LLM
python evaluate.py   # advice check and faithfulness scores
```

## What's in the repo

| File | What it does |
|---|---|
| `app.py` | Streamlit web app |
| `agent.py` | Agent loop and system prompt |
| `tools.py` | The two data tools |
| `sentiment.py` | Loads the fine-tuned model and labels text |
| `ablation.py` | Compares the sentiment model with a general LLM |
| `evaluate.py` | Checks briefings for advice and faithfulness |
| `ingest.py`, `search.py` | Early experiment: semantic search over an Apple 10-K |
| `brain.py`, `analyze.py`, `hello_embeddings.py` | Early prompt, JSON output and embedding experiments |
| `PROGRESS.md` | Build notes |

## Limitations

- Sentiment is based on headlines only, not full articles.
- The agent doesn't use the 10-K search yet.
- Data comes from Yahoo Finance through `yfinance`, so some fields can be missing or delayed.
- The faithfulness judge is also Claude Haiku 4.5, so it may miss mistakes the agent makes.

This is an educational project, not investment advice.
