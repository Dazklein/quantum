from sentence_transformers import SentenceTransformer
import io
import tiktoken
import os
import numpy as np, uuid
from qdrant_client import QdrantClient
import time

chunk_count = 0

def chunk(text: str, max_tokens: int = 750, overlap: int = 100, enc=None):
    global chunk_count
    
    enc = enc or tiktoken.get_encoding('cl100k_base')
    tokens = enc.encode(text)
    start = 0
    while start < len(tokens):
        end = start + max_tokens
        chunk = enc.decode(tokens[start:end])
        yield chunk
        chunk_count = chunk_count + 1
        start = end - overlap

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

client = QdrantClient(url='http://localhost:6333')

client.recreate_collection(
    collection_name='docs',
    vectors_config={"size": 384, "distance": "Cosine"}
)

starttime = time.time()

for fileName in os.listdir('knowledge_base'):
    f = io.open('knowledge_base/' + fileName, 'r', encoding='utf-8')
    text = f.read()
    f.close()

    chunk_list = list(chunk(text))
    points = []
    
    for i, textItem in enumerate(chunk_list):
        emb = model.encode(textItem)
        
        points.append({
            "id": str(uuid.uuid4()),
            "vector": emb.tolist(),
            "payload": {
                "docName": fileName,
                "chunk": i,
                "text": textItem
            }
        })

    client.upsert(collection_name='docs', points=points)
    print(f'File is done ({fileName})')

print(f'Creating index is done (Count of Chunks: {chunk_count}. Execution time: {(time.time() - starttime):.2f} с.)')

print('Check search')
question = 'Как называется школа магии?'
print(f'Q: {question}')

q_emb = model.encode(question, normalize_embeddings=True)

hits = client.search(
    collection_name='docs',
    query_vector=q_emb,
    limit=5
)

snapshot_info = client.create_snapshot(
    collection_name="docs"
)

print('Search results:')
print([f'{h.payload.get('text')} Источник: Файл - {h.payload.get('docName')}, Чанк - {h.payload.get('chunk')};\n' for h in hits])
print('Done')

