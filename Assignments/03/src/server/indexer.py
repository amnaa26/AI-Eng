"""
The indexer

Reads the text files and stores them in ChromaDB in two collections:

    documents   one item per file (the original starter design)
    sections    one item per headed section, with metadata   <- Part A improvement

Uses the multilingual embedding model intfloat/multilingual-e5-small.
"""

import os

# Silence the sentence-transformers progress bars.
os.environ["TQDM_DISABLE"] = "1"

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pathlib import Path
from server.config import CONFIG

# E5 expects a marker on stored documents.
EMBEDDING_FUNCTION = SentenceTransformerEmbeddingFunction(
    model_name=CONFIG["embedding_model"]
)
E5_DOCUMENT_PREFIX = "passage: "


def load_text_files(documents_path: Path) -> list[dict]:
    """
    Read every .txt file in the given folder.

    Returns:
        [{"filename": "xxx.txt", "content": "..."}, ...]
    """
    files = []

    for txt_file in sorted(documents_path.glob("*.txt")):
        content = txt_file.read_text(encoding="utf-8")
        files.append({
            "filename": txt_file.name,
            "content": content,
        })
        print(f"  read: {txt_file.name} ({len(content)} chars)")

    return files


def is_heading(line: str) -> bool:
    """
    A heading in the cafe files is a short line written in capitals,
    e.g. "WHEN WE ARE OPEN" or "WITHOUT MILK".
    """
    stripped = line.strip()
    return (
        bool(stripped)
        and len(stripped) <= 60
        and stripped == stripped.upper()
        and any(ch.isalpha() for ch in stripped)
    )


def split_into_sections(filename: str, content: str) -> list[dict]:
    """
    Split one file into sections, one per capitalised heading.

    PART A IMPROVEMENT (chunking + metadata).
    The starter stores each whole file as one vector, so a search for
    "is there wifi?" returns all of faq.txt (payment, children, animals ...).
    Here every heading becomes its own chunk, and each chunk keeps:

      - the document title and heading at its top, so the chunk still makes
        sense on its own ("contextual chunk header"), and
      - metadata (source file, section name, position) that the search tool
        can print and filter on.

    Returns:
        [{"id": "faq.txt#animals", "text": "...", "metadata": {...}}, ...]
    """
    # The first non-empty line is the document title (some files start blank).
    lines = content.strip().splitlines()
    title = lines[0].strip() if lines else filename

    sections: list[dict] = []
    heading = "INTRODUCTION"
    body: list[str] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if not text:
            return
        index = len(sections)
        slug = heading.lower().replace(" ", "-").replace("?", "")
        sections.append({
            "id": f"{filename}#{index:02d}-{slug}",
            "text": f"{title}\n{heading}\n\n{text}",
            "metadata": {
                "source": filename,
                "section": heading,
                "title": title,
                "chunk_index": index,
            },
        })

    for line in lines[1:]:
        if is_heading(line):
            flush()
            heading = line.strip()
            body = []
        else:
            body.append(line)
    flush()

    # A file with no headings (or a single line) becomes one section.
    if not sections and content.strip():
        heading, body = "FULL TEXT", [content.strip()]
        flush()

    return sections


def index_sections(
    files: list[dict],
    client,
    collection_name: str = "sections",
) -> int:
    """
    Store every section of every file in its own collection.

    Returns:
        How many sections were indexed.
    """
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)

    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION,
    )

    sections = [s for f in files for s in split_into_sections(f["filename"], f["content"])]
    collection.add(
        ids=[s["id"] for s in sections],
        documents=[f'{E5_DOCUMENT_PREFIX}{s["text"]}' for s in sections],
        metadatas=[s["metadata"] for s in sections],
    )
    return len(sections)


def index_documents(
    documents_path: Path,
    chroma_path: Path,
    collection_name: str = "documents",
    sections_collection_name: str | None = "sections",
) -> int:
    """
    Index the text files into ChromaDB, one document per file.

    Args:
        documents_path: folder holding the .txt files
        chroma_path: where ChromaDB stores its data
        collection_name: name of the collection
        sections_collection_name: name of the chunked collection, or None to skip it

    Returns:
        How many documents were indexed.
    """
    print("=== Indexing ===")
    print(f"Documents: {documents_path}")
    print(f"ChromaDB:  {chroma_path}")

    # 1. Read the files
    print("\n[1] Reading the text files")
    files = load_text_files(documents_path)
    print(f"  -> {len(files)} files read")

    if not files:
        print("Warning: no text files found")
        return 0

    # 2. Open ChromaDB in persistent mode
    print("\n[2] Opening ChromaDB")
    client = chromadb.PersistentClient(path=str(chroma_path))

    # Drop any existing collection and start over. Adding an id that already
    # exists does not overwrite it, so rebuilding in place would not work.
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"  dropped the existing collection '{collection_name}'")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION
    )
    print(f"  created collection '{collection_name}'")
    print(f"  embedding model: {CONFIG['embedding_model']}")

    # 3. Store the files. One file is one document, and its name is its id.
    print("\n[3] Indexing")

    collection.add(
        ids=[f["filename"] for f in files],
        documents=[f'{E5_DOCUMENT_PREFIX}{f["content"]}' for f in files],
        metadatas=[{"source": f["filename"]} for f in files],
    )
    for f in files:
        print(f"  {f['filename']}: {len(f['content'])} chars")

    # 4. Part A improvement: also store every section as its own item
    if sections_collection_name:
        print("\n[4] Indexing sections (chunked, with metadata)")
        count = index_sections(files, client, sections_collection_name)
        print(f"  -> {count} sections in collection '{sections_collection_name}'")

    print(f"\n=== Done: {len(files)} documents indexed ===")
    return len(files)


def main() -> None:
    """Entry point for the rag-index command."""
    index_documents(
        documents_path=CONFIG["documents_path"],
        chroma_path=CONFIG["chroma_path"],
    )


# When run directly
if __name__ == "__main__":
    main()
