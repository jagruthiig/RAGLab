# Embeddings and vector search

This milestone adds two pieces: a local text embedder and a small vector index.

## Embeddings

An embedding model turns text into a list of numbers. Texts with related meaning often have vectors that point in similar directions in the embedding space. The model learns this representation during training; RAGLab uses the model rather than trying to invent the numbers itself.

The first adapter uses Sentence Transformers with the model sentence-transformers/all-MiniLM-L6-v2. It runs locally after the model has been downloaded. The dependency is optional so the rest of RAGLab and its tests can run without installing the model stack.

Install it with:

~~~bash
pip install -e ".[embeddings]"
~~~

## Vector index

VectorIndex stores a vector for each chunk and ranks chunks by cosine similarity to a query vector.

For two vectors A and B:

~~~text
cosine_similarity(A, B) = (A · B) / (||A|| * ||B||)
~~~

The score is closer to 1 when the vectors point in a similar direction, around 0 when they are perpendicular, and closer to -1 when they point in opposite directions.

This first index is deliberately simple: it keeps vectors in memory and checks every stored vector for each search. That makes it easy to inspect and test, but search gets slower as the collection grows. A dedicated vector database or approximate nearest-neighbor index can replace it later.

## Example

~~~python
from raglab.chunking import chunk_document
from raglab.documents import load_directory
from raglab.embedding import SentenceTransformerEmbedder
from raglab.vector_store import VectorIndex

documents = load_directory("data/raw")
chunks = [
    chunk
    for document in documents
    for chunk in chunk_document(document)
]

embedder = SentenceTransformerEmbedder()
vectors = embedder.embed([chunk.text for chunk in chunks])

index = VectorIndex()
index.add(chunks, vectors)

question = "How does retrieval help a language model?"
query_vector = embedder.embed([question])[0]

for result in index.search(query_vector, top_k=3):
    print(result.score, result.chunk.metadata["source"])
    print(result.chunk.text)
~~~

The example embeds chunks once when building the index. A real application should persist the index and record which embedding model produced its vectors. Query vectors must come from the same model and embedding configuration as the indexed vectors.

## Current limits

- The index is in memory; it does not save vectors to disk.
- Search is exact cosine similarity and scans all stored chunks.
- The embedding model must be installed and downloaded separately.
- The index checks vector dimensions, finite values, and zero vectors, but does not know whether two vectors came from the same model. Use the same embedder for indexing and queries.
