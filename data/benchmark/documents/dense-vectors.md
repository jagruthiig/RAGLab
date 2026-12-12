# Dense vector retrieval

An embedding model converts a piece of text into a numeric vector. Texts with related meanings can have vectors that are close under a similarity measure such as cosine similarity. Dense retrieval embeds both document chunks and user queries, then searches for chunks whose vectors are similar to the query vector. It can find related concepts even when the exact words differ.
