Phase 3 - achieved. Tried different prompts to manuever the AI to give me exatly what I want.
    - Potholes: AI was making new numbers and percentages, and it was giving unwanted advice which can in the future turn into wrong. 
    - Fixes: wanted ai to give insight instead of telling us what to do. 

Phase 4 - achieved. Made and API template that the AI formatted the response in a way thats easier to put into blocks for later use

Phase 5 - achived -- Tool-suing agent 
    - Defined two tools (get_stock_info, get_recent_news) backed by yfinance 
    - built the agent loop: model requests a tool -> code runs it -> result returned -> model continues 
    - Agent now cites real figures (price, P/E, revenue) instead of of hallucinating them 

Phase 6 and 7 — achieved -- trained the model 
    - Trained DistilBERT sentiment classifier: 85.7% accuracy, 0.845 macro-F1

Phase 8 - achieved 
    - took the trained model from Colab and proved that its working with my model. 
    - Integrated trained model (sentiment.py) and ran ablation vs LLM baseline: 0.839 vs 0.740 macro-F1 on held-out data