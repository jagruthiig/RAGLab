# Grounded question answering

RAGLab now connects retrieval to text generation through a small RAG pipeline. It retrieves chunks, builds a prompt from those chunks, asks a language-model adapter to answer using that evidence, and returns the answer with source citations.

## Example

```python
from raglab.rag import OpenAIChatGenerator, RAGPipeline

pipeline = RAGPipeline(
    retriever,
    OpenAIChatGenerator(model="gpt-4o-mini"),
    top_k=5,
)

response = pipeline.answer("What does the document say about BM25?")
print(response.answer)

for citation in response.citations:
    print(citation.label, citation.source, citation.chunk_id)
```

Install the optional provider dependency:

```powershell
pip install -e ".[generation]"
```

Set the API key in your shell before running your application. In PowerShell:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
```

Do not commit API keys to Git. The OpenAI client reads the key from the environment by default.

## How citations work

The pipeline labels each retrieved chunk as S1, S2, and so on. Those labels are included in the prompt, and the model is instructed to cite them inline. The response also includes a structured list of the exact chunks supplied to the model, including source paths and chunk IDs.

The structured list is the traceable evidence record. The answer-evaluation module checks whether inline labels exist in that list and reports citation precision and sentence-level coverage. These checks do not verify that a cited chunk actually supports the associated claim.

## Abstention and limits

If retrieval returns no candidates (or all candidates are filtered by min_score), the pipeline returns a fixed abstention response without calling the model. If candidates exist, the prompt tells the model to abstain when the evidence is insufficient. Prompt instructions reduce unsupported answers but cannot guarantee that a language model will always follow them.

The optional OpenAI adapter requires network access and an API key. The retrieval components can still be tested with a fake generator and do not require a paid model. This first version supports one text-generation provider; local model adapters can implement the same TextGenerator interface later.
