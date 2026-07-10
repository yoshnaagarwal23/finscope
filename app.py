"""FinScope — web interface for the equity research agent."""
import streamlit as st

st.set_page_config(page_title="FinScope", page_icon="📊", layout="centered")

st.title("📊 FinScope")
st.caption("AI equity research analyst — grounded in real data, powered by a "
           "fine-tuned sentiment model.")

@st.cache_resource                     # load the agent once, not on every rerun
def get_agent():
    from agent import run_agent        # heavy imports happen here, after UI shows
    return run_agent

ticker = st.text_input("Enter a stock ticker", value="AAPL",
                       help="e.g. AAPL, MSFT, KO, NKE").strip().upper()

if st.button("Analyze", type="primary"):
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