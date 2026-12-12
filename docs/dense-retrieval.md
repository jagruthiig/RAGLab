# Dense retrieval

The vector index works with numbers, not sentences. Until now, the example code had to call the embedder and index separately every time it searched.

`DenseRetriever` puts those steps behind a small interface:

1. `add_chunks(chunks)` embeds each chunk and stores the vectors with the chunks.
2. `retrieve(question, top_k=5)` embeds the question and asks the index for the closest chunks.

The same embedder instance is used for both steps. This matters because document chunks and questions need to live in the same vector space for their similarity scores to be meaningful.

## Example

```python
from raglab.chunking import chunk_document
from raglab.documents import load_directory
from raglab.embedding import SentenceTransformerEmbedder
from raglab.retrieval import DenseRetriever

documents = load_directory("data/raw")
chunks = [
    chunk
    for document in documents
    for chunk in chunk_document(document)
]

retriever = DenseRetriever(SentenceTransformerEmbedder())
retriever.add_chunks(chunks)

for result in retriever.retrieve("What does the document explain?", top_k=3):
    print(result.score, result.chunk.metadata["source"])
    print(result.chunk.text)
```

This is still dense retrieval only. The index is in memory and scans all stored vectors. There is no keyword search, reranking, answer generation, or persistent storage yet.
