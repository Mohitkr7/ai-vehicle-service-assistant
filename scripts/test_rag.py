import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vehicle_assistant.core.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()

questions = [
    "What is the engine oil pressure?",
    "What are common vehicle service intervals?",
    "What causes engine overheating?",
]

for question in questions:
    print(f"\n{'='*50}")
    print(f"Q: {question}")
    print(f"{'='*50}")
    response = pipeline.query(question)
    print(f"A: {response.answer}")
    print(f"\nSources used: {len(response.sources)}")
    for s in response.sources:
        print(f"  - {s['metadata'].get('source')} (score: {s['score']})")