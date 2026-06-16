import json
from pathlib import Path
from sentence_transformers import SentenceTransformer, util

# 1. load the chunks saved in Phase 1
chunks = json.loads(Path("chunks.json").read_text())
print(f"Loaded {len(chunks)} chunks.")

# 2. Embed every chunk -> 202 meaning-vectors.
model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = model.encode(chunks, show_progress_bar=True)

# 3. search: embed the question, score it against all chunk,s take the closest.
def search(query, top_k=3):
    query_embedding = model.encode(query)
    scores = util.cos_sim(query_embedding, chunk_embeddings)[0] # 202 scores 
    top = scores.topk(top_k)
    return [(float(s), chunks[int(i)]) for s, i in zip(top.values, top.indices)]

question = "When does Apple's fiscal year end?"
print(f"\nQ: {question}\n")
for score, chunk in search(question):
    print(f"[score {score:.3f}] {chunk[:280]}\n")
    