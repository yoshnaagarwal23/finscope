import json
import anthropic
from dotenv import load_dotenv
import tools

load_dotenv()
client = anthropic.Anthropic()

TOOLS = [
    {
        "name": "get_stock_info",
        "description": "Get current price, valuation metrics (P/E, market cap), "
                       "and fundamentals for a stock ticker.",
        "input_schema": {
            "type": "object",
            "properties": {"ticker": {"type": "string", "description": "e.g. AAPL"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "get_recent_news",
        "description": "Get recent news headlines and summaries for a stock ticker.",
        "input_schema": {
            "type": "object",
            "properties": {"ticker": {"type": "string", "description": "e.g. AAPL"}},
            "required": ["ticker"],
        },
    },
]

# 2. Map each tool name to the real Python Function
TOOL_FUNCTIONS = {
    "get_stock_info": tools.get_stock_info,
    "get_recent_news": tools.get_recent_news,
}

SYSTEM_PROMPT = """You are an equity research analyst. Use your tools to gather real
data before analyzing a company: fetch its fundamentals and recent news, then write a
balanced briefing that CITES the actual numbers you retrieved.

The news tool tags each headline with a sentiment label (positive/negative/neutral)
from a specialized model fine-tuned on financial text. Trust these labels over your
own impression, and summarize the overall news sentiment based on them.

Rules:
- Always call the tools for figures; never rely on memory for numbers.
- If a metric came back empty/None, say so rather than guessing.
- Give no buy/sell/hold call. Inform the decision; don't make it."""

def run_agent(user_question: str) -> str:
    messages = [{"role": "user", "content": user_question}]

    while True: 
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1200,
            system= SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        if response.stop_reason == "end_turn":       # model is done -> final answer
            return "".join(b.text for b in response.content if b.type == "text")

        if response.stop_reason == "tool_use":       # model wants data
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f" [calling {block.name}({block.input})]")
                    func = TOOL_FUNCTIONS[block.name]
                    try:
                        result = func(**block.input)
                    except Exception as e:
                        result = {"error": str(e)}     # resport failure
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, default=str),
                    })
            messages.append({"role": "user", "content": tool_results})

if __name__ == "__main__":
    answer = run_agent("Give me a research briefing on Apple (AAPL).")
    print("\n" + "=" * 60 + "\n" + answer)
    
