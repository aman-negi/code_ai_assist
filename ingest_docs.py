import json
import uuid
from pathlib import Path

import chromadb
import ollama
import requests

from bs4 import BeautifulSoup

from crawler import crawl_site


# -------------------------
# CONFIG
# -------------------------

CHUNK_SIZE = 800
MAX_PAGE_SIZE = 200_000

EMBED_MODEL = "mxbai-embed-large"

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "trading_docs"


# -------------------------
# CHROMA
# -------------------------

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# -------------------------
# TEXT EXTRACTION
# -------------------------

def extract_text(html: str) -> str:

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    for tag in soup(
        [
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "noscript",
        ]
    ):
        tag.decompose()

    text = soup.get_text(
        separator="\n",
        strip=True
    )

    lines = []

    for line in text.splitlines():

        line = line.strip()

        if line:
            lines.append(line)

    return "\n".join(lines)


# -------------------------
# CHUNKING
# -------------------------

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE
):

    paragraphs = text.split("\n")

    chunks = []

    current = ""

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if len(current) + len(paragraph) > chunk_size:

            if current:
                chunks.append(
                    current.strip()
                )

            current = paragraph

        else:

            current += "\n" + paragraph

    if current:
        chunks.append(
            current.strip()
        )

    return chunks


# -------------------------
# EMBEDDING
# -------------------------

def create_embedding(text: str):

    try:

        response = ollama.embeddings(
            model=EMBED_MODEL,
            prompt=text
        )

        return response["embedding"]

    except Exception as e:

        print(
            f"Embedding failed: {e}"
        )

        return None



# -------------------------
# STORE CHUNKS
# -------------------------
def get_collection(category: str):

    return client.get_or_create_collection(
        name=category
    )


def store_document(
    text: str,
    source: str,
    category: str
):

    collection = get_collection(
        category
    )

    chunks = chunk_text(text)

    print(
        f"Chunks: {len(chunks)}"
    )

    for idx, chunk in enumerate(chunks):

        embedding = create_embedding(
            chunk
        )

        if embedding is None:
            continue

        try:

            collection.add(
                ids=[
                    str(uuid.uuid4())
                ],

                documents=[
                    chunk
                ],

                embeddings=[
                    embedding
                ],

                metadatas=[
                    {
                        "source": source,
                        "category": category,
                        "chunk": idx
                    }
                ]
            )

        except Exception as e:

            print(
                f"Failed chunk {idx}: {e}"
            )
# -------------------------
# URL PROCESSING
# -------------------------

def ingest_url(
    url: str,
    category: str
):

    print(
        f"\nIndexing: {url}"
    )

    try:

        response = requests.get(
            url,
            timeout=30,
            headers={
                "User-Agent":
                "Mozilla/5.0"
            }
        )

        response.raise_for_status()

    except Exception as e:

        print(
            f"Request failed: {e}"
        )

        return

    text = extract_text(
        response.text
    )

    if not text:

        print(
            "No text extracted"
        )

        return

    if len(text) > MAX_PAGE_SIZE:

        print(
            f"Skipping huge page ({len(text)} chars)"
        )

        return

    store_document(
        text=text,
        source=url,
        category=category
    )


# -------------------------
# LOCAL DOCS
# -------------------------

def ingest_local_docs():

    docs_path = Path("./docs")

    if not docs_path.exists():

        print(
            "No local docs folder"
        )

        return

    for file in docs_path.rglob("*.md"):

        print(
            f"\nIndexing local doc: {file}"
        )

        try:

            text = file.read_text(
                encoding="utf-8"
            )

            store_document(
                text=text,
                source=str(file),
                category="project_docs"
            )

        except Exception as e:

            print(
                f"Failed {file}: {e}"
            )


# -------------------------
# MAIN
# -------------------------
def main():

    with open(
        "sources.json",
        "r",
        encoding="utf-8"
    ) as f:

        sources = json.load(f)

    for category, configs in sources.items():

        print(
            f"\n{'='*80}"
        )

        print(
            f"Category: {category}"
        )

        print(
            f"{'='*80}"
        )

        for config in configs:

            root_url = config["url"]

            depth = config.get(
                "depth",
                2
            )

            print(
                f"\nCrawling:"
            )

            print(
                f"URL: {root_url}"
            )

            print(
                f"Depth: {depth}"
            )

            urls = crawl_site(
                root_url=root_url,
                max_depth=depth
            )

            urls = list(
                set(urls)
            )

            print(
                f"Found {len(urls)} URLs"
            )

            for url in urls:

                try:

                    ingest_url(
                        url=url,
                        category=category
                    )

                except Exception as e:

                    print(
                        f"Failed {url}"
                    )

                    print(e)

    ingest_local_docs()

    print(
        "\nIndexing Complete"
    )

    
if __name__ == "__main__":
    main()