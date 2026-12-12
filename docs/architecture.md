# How RAGLab is put together

The goal is to build a RAG system one piece at a time, so each part can be understood and tested on its own.

## Current pipeline

This is what the code does today:

~~~text
.txt / .md files
      |
      v
load_directory()
      |
      v
Document
      |
      v
chunk_document()
      |
      v
Chunk objects
~~~

The loader reads UTF-8 text and Markdown files, normalizes line endings, and records where each document came from. The chunker splits a document into smaller character windows. Each chunk keeps the parent document ID, source metadata, and its position in the original normalized text.

## What comes next

The chunks will eventually be embedded and indexed so a user can search for relevant passages. After retrieval works, answer generation and evaluation can be added. Those parts are not implemented yet.

I'll keep the components separate so that retrieval or chunking approaches can be changed without rewriting the whole application.
