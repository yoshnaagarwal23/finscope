"""Real-data tools the agent can call, powered by yfinance."""
import yfinance as yf
from sentiment import classify_sentiment


def get_stock_info(ticker: str) -> dict:
    """Key facts and valuation metrics for a ticker."""
    info = yf.Ticker(ticker).info
    keys = ["longName", "sector", "industry", "currentPrice", "marketCap",
            "trailingPE", "forwardPE", "priceToBook", "dividendYield",
            "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "profitMargins",
            "revenueGrowth", "totalRevenue", "freeCashflow"]
    return {k: info.get(k) for k in keys}  # .get() = no crash if a key is missing


def get_recent_news(ticker: str, count: int = 5) -> list:
    """Recent news headlines and summaries for a ticker."""
    items = []
    for article in yf.Ticker(ticker).news[:count]:
        c = article.get("content", article)  # current yfinance nests fields under "content"
        title = c.get("title") or ""
        s = classify_sentiment(title) if title else {"label": "neutral", "confidence": 0.0}
        items.append({
            "title": title,
            "summary": c.get("summary"),
            "publisher": (c.get("provider") or {}).get("displayName"),
            "sentiment": s["label"],
            "sentiment_confidence": s["confidence"],
        })
    return items
