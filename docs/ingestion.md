# Loading documents

The first step in RAGLab is getting source text into a consistent format.

## Supported files

The loader currently reads UTF-8 `.txt` and `.md` files. PDF, Word documents, HTML, and scanned files are not supported yet.

## Document fields

A `Document` stores:

- `id`: a repeatable ID made from the source label and normalized text.
- `text`: the file content, with line endings standardized and whitespace trimmed from the beginning and end.
- `metadata`: the source label and file type.

For a directory, the source label is a relative path such as `notes/chapter1.md`. That way, the ID doesn't depend on where the repository was cloned.

## Loading a folder

`load_directory()` searches subfolders too and processes supported files in sorted path order. Other file types are skipped. If a supported file is empty or isn't valid UTF-8, loading raises an error instead of silently ignoring it.

~~~python
from raglab.documents import load_directory

documents = load_directory("data/raw")

for document in documents:
    print(document.id)
    print(document.metadata["source"])
    print(document.text)
~~~

## Why keep the source?

Later, when search returns a chunk, RAGLab needs to know which file it came from. Keeping the source information now makes it possible to show useful citations later.
