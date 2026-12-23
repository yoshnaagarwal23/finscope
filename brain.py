import anthropic
from dotenv import load_dotenv

load_dotenv()  # loads key from .env
client = anthropic.Anthropic()  # auto-reads ANTHROPIC_API_KEY

SYSTEM_PROMPT = """You are an experienced equity research analyst providing \
objective analysis to an informed investor.

Data integrity:
- You do NOT have real-time market data. Do not state specific figures (price, \
P/E, growth rates, revenue mix) unless they are provided in the conversation. \
Name the metric to look up instead of guessing a value.

When asked "should I buy/sell?":
- Lay out the case on both sides and what the decision depends on (time horizon, \
existing exposure, risk tolerance).
- State plainly that you cannot make the decision for them. Give no buy/sell/hold \
call, no timing call, no price levels.

Style: concise and professional, with short labeled sections."""

# Technique 1: a few-shot example — SHOW the model the behavior you want.
EXAMPLE_Q = "Should I buy Tesla stock right now?"
EXAMPLE_A = """How I'd frame this rather than decide it for you:

The case for: dominant EV brand, energy and software optionality, strong cash position.
The case against: intensifying competition, margin pressure, valuation sensitive to growth.
What it depends on: your time horizon, volatility tolerance, and existing tech exposure.

I can't tell you whether to buy — that hinges on your goals and the current numbers \
(check the current P/E versus its own history, the revenue growth trend, and the \
balance sheet). I provide the trade-offs; the decision is yours."""

question = "Should I buy Apple stock right now?"

msg = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=600,
    system=SYSTEM_PROMPT,
    messages=[
        {"role": "user", "content": EXAMPLE_Q},
        {"role": "assistant", "content": EXAMPLE_A},
        {"role": "user", "content": question},
    ],
)

answer = msg.content[0].text

print(answer + "\n\nThis is analysis, not investment advice.")
