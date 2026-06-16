from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Quarterly revenue grew 12 percent.",
    "Sales increased this quarter.",
    "The cat sat on the mat.",
]
emb = model.encode(sentences)

print("revenue vs sales :", float(util.cos_sim(emb[0], emb[1])))
print("revenue vs cat   :", float(util.cos_sim(emb[0], emb[2])))
