"""FinScope — web interface for the equity research agent."""
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="FinScope", page_icon="📊", layout="centered")

st.title("📊 FinScope")
st.caption("AI equity research analyst — grounded in real data, powered by a "
           "fine-tuned sentiment model.")


@st.cache_resource                     # load the agent once, not on every rerun
def get_agent():
    from agent import run_agent        # heavy imports happen here, after UI shows
    return run_agent


@st.cache_data(ttl=900, show_spinner=False)
def get_closes(symbol: str) -> list:
    """Daily closing prices for the last six months."""
    history = yf.Ticker(symbol).history(period="6mo", auto_adjust=False)
    return [] if history.empty else history["Close"].dropna().tolist()


def show_price_line(symbol: str) -> None:
    try:
        closes = get_closes(symbol)
    except Exception:
        closes = []     # the briefing still works without the price line
    if len(closes) < 2:
        st.caption("No price history found for this ticker.")
        return
    change = closes[-1] / closes[0] - 1
    st.metric("Latest price", f"{closes[-1]:,.2f}", f"{change:+.1%} over 6 months",
              chart_data=closes, chart_type="line", border=True)


ticker = st.text_input("Enter a stock ticker", value="AAPL",
                       help="e.g. AAPL, MSFT, KO, NKE").strip().upper()

analyze_clicked = st.button("Analyze", type="primary")

if ticker:
    show_price_line(ticker)

if analyze_clicked:
    if not ticker:
        st.warning("Please enter a ticker symbol.")
    else:
        run_agent = get_agent()
        with st.spinner(f"Researching {ticker}… fetching data, scoring news, writing briefing"):
            try:
                st.markdown(run_agent(f"Give me a research briefing on {ticker}."))
            except Exception as e:
                st.error(f"Something went wrong: {e}")

st.divider()
st.caption("Educational project. This is analysis, not investment advice.")
