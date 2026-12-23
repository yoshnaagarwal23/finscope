import json
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

SYSTEM_PROMPT = """You are an equity research analyst. Analyze the company the user \
names and respond with ONLY a JSON object — no preamble, no markdown fences, no text \
outside the JSON. Use exactly this schema:

{
  "ticker": "string, the stock symbol",
  "summary": "string, one-sentence neutral overview",
  "bull_case": ["array of 2-4 concise strings"],
  "bear_case": ["array of 2-4 concise strings"],
  "key_risks": ["array of 2-4 concise strings"],
  "metrics_to_check": ["array of 2-4 strings naming figures the investor should look up"]
}

Do not invent specific numbers. In metrics_to_check, name what to look up rather than \
asserting values."""


def analyze(company: str) -> dict:
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Analyze {company}."}],
    )
    raw = msg.content[0].text.strip()

    # Safety net: strip ```json fences if the model adds them.
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON found, Model returned:\n{raw}")

    try:
        return json.loads(raw[start:end + 1])  # turns the JSON text into a Python dict
    except json.JSONDecodeError:
        print("Could not parse. Raw response was:\n", raw)  # fails with context
        raise


if __name__ == "__main__":
    result = analyze("Apple")

    print("TICKER:", result["ticker"])
    print("\nSUMMARY:", result["summary"])
    print("\nBULL CASE:")
    for point in result["bull_case"]:
        print("  +", point)
    print("\nBEAR CASE:")
    for point in result["bear_case"]:
        print("  -", point)
    print("\nMETRICS TO CHECK:", ", ".join(result["metrics_to_check"]))
