import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vehicle_assistant.core.embedder import EmbeddingService
from vehicle_assistant.db.vector_store import VectorStore

embedder = EmbeddingService()
vs = VectorStore()

query = "engine oil change"
embedding = embedder.embed_query(query)
results = vs.search(embedding, top_k=3)

for i, r in enumerate(results):
    print(f"Result {i+1} (score: {r['score']}):")
    print(r["content"][:200])
    print("---")