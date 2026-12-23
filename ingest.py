from pathlib import Path
import json
from sec_edgar_downloader import Downloader
from bs4 import BeautifulSoup

TICKER = "AAPL"

dl = Downloader("FinScope", "agarwalyoshna@gmail.com", ".")
dl.get("10-K", TICKER, limit=1, download_details=True)

filing_dir = Path("sec-edgar-filings") / TICKER / "10-K"
html_path = next(filing_dir.rglob("primary-document.html"))
print("Found filing:", html_path)

soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="ignore"),
                     "html.parser")
for tag in soup(["script", "style"]):
    tag.decompose()
text = " ".join(soup.get_text(separator=" ").split())  # collapse whitespace
print("Characters of text:", len(text))


def chunk_text(text, size=200, overlap=40):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        start += size - overlap
    return chunks


chunks = chunk_text(text)
print("Number of chunks:", len(chunks))

Path("chunks.json").write_text(json.dumps(chunks, indent=2))
print("Saved chunks.json")
print("\n--- sample chunk ---\n", chunks[len(chunks) // 2][:400])
