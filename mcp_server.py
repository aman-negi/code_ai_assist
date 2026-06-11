from mcp.server.fastmcp import FastMCP
import chromadb
import ollama
from ddgs import DDGS
from pathlib import Path
import os
from datetime import datetime
from typing import Literal

LOG_FILE = "mcp_debug.log"

def log(msg):
    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.now()} - {msg}\n")

print("Loading Chroma")
mcp = FastMCP("TradingAssistant")
print("Chroma Loaded")
log("FASTMCP CREATED")

BASE_DIR = Path(__file__).parent
client = chromadb.PersistentClient(path=str(BASE_DIR / "chroma_db"))

def get_collection(name: str):
    return client.get_collection(name)

# ---------------------------------------------------------------------------
# INTERNAL HELPERS (Not exposed to the AI)
# ---------------------------------------------------------------------------

def _search_docs(query: str, category: str, n_results: int = 5) -> str:
    """Internal helper to query ChromaDB."""
    try:
        collection = get_collection(category)
    except Exception:
        return f"Database error: Category '{category}' not found."

    try:
        embedding = ollama.embeddings(model="mxbai-embed-large", prompt=query)["embedding"]
        results = collection.query(query_embeddings=[embedding], n_results=n_results)
        
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        
        if not docs:
            return f"No relevant results found in '{category}' for query: {query}"

        output = []
        for doc, meta in zip(docs, metadatas):
            source = meta.get("source", "unknown")
            output.append(f"SOURCE: {source}\nCONTENT:\n{doc}\n{'-'*40}")
            
        return "\n\n".join(output)
    except Exception as e:
        return f"Search failed: {str(e)}"

# ---------------------------------------------------------------------------
# MCP TOOLS (Exposed to the AI)
# ---------------------------------------------------------------------------

@mcp.tool()
def search_local_documentation(
    query: str,
    category: Literal[
        "broker_docs", 
        "framework_docs", 
        "trading_frameworks", 
        "strategy_sources", 
        "project_docs"
    ],
    n_results: int = 5
) -> str:
    """
    Search the local offline vector database for documentation and guides.
    
    Use the 'category' parameter to direct your search:
    - "broker_docs": For FYERS V3 API documentation (order placement, websockets, auth).
    - "framework_docs": For FastAPI, Pydantic, SQLAlchemy, and Pytest documentation.
    - "trading_frameworks": For Backtrader and Freqtrade documentation.
    - "strategy_sources": For quantitative trading strategies, risk management, and entry/exit rules.
    - "project_docs": For local project files and internal Markdown documentation.
    """
    return _search_docs(query=query, category=category, n_results=n_results)

@mcp.tool()
def search_all_local_documentation(query: str, n_results: int = 2) -> str:
    """
    Perform a broad search across ALL local databases simultaneously.
    Use this ONLY when you are unsure which specific category to search, or when 
    cross-referencing information between a broker (FYERS) and a framework (e.g., Backtrader).
    """
    collections = [
        "broker_docs", "framework_docs", "trading_frameworks", 
        "strategy_sources", "aws_docs", "project_docs"
    ]
    
    try:
        embedding = ollama.embeddings(model="mxbai-embed-large", prompt=query)["embedding"]
    except Exception as e:
        return f"Embedding failed: {e}"

    output = []
    for name in collections:
        try:
            collection = get_collection(name)
            results = collection.query(query_embeddings=[embedding], n_results=n_results)
            docs = results["documents"][0]
            if docs:
                output.append(f"\n=== RESULTS FROM: {name.upper()} ===")
                output.extend(docs)
        except Exception:
            continue

    if not output:
        return "No results found across any local databases."
    return "\n".join(output)

@mcp.tool()
def live_web_search(query: str, max_results: int = 5) -> str:
    """
    Search the live internet using DuckDuckGo.
    Use this to find current events, real-time bug fixes, recent GitHub issues, 
    or information that is missing from the local database.
    """
    log("live web search initiated : "+query)
    output = []
    
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results)
            for idx, r in enumerate(results, 1):
                title = r.get("title", "")
                body = r.get("body", "")
                url = r.get("href", "")
                output.append(f"RESULT {idx}\nTITLE: {title}\nURL: {url}\nSUMMARY: {body}\n")
                
        if not output:
            log("no result found : ")
            return "No web results found."
        log("result found : "+str("\n".join(output)))    
        return "\n".join(output)
    except Exception as e:
        log(f"Web search failed: {e}")  
        return f"Web search failed: {e}"

@mcp.tool()
def comprehensive_strategy_research(strategy_name: str) -> str:
    """
    Performs deep research on a specific trading strategy by simultaneously querying 
    local offline knowledge and live web data.
    
    Use this when building a new trading bot and you need mathematical formulas, 
    entry/exit rules, and Python implementation ideas for a specific strategy.
    """
    enhanced_query = f"{strategy_name} trading strategy python implementation entry exit rules risk management"
    
    local_results = _search_docs(query=enhanced_query, category="strategy_sources", n_results=4)
    web_results = live_web_search(query=enhanced_query, max_results=5)

    return f"=== LOCAL STRATEGY KNOWLEDGE ===\n{local_results}\n\n=== LIVE WEB RESEARCH ===\n{web_results}"

@mcp.tool()
def read_local_file(absolute_path: str) -> str:
    """
    Read the contents of a local file on the system.
    Use this to inspect code files, logs, or JSON configurations before making changes.
    """
    try:
        with open(absolute_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Failed to read file: {e}"

@mcp.tool()
def write_local_file(absolute_path: str, content: str) -> str:
    """
    Create or completely overwrite a local file with new content.
    WARNING: Provide the absolute path and the ENTIRE complete file content. Do not output partial code blocks.
    """
    try:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(os.path.abspath(absolute_path)), exist_ok=True)
        with open(absolute_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully saved file to {absolute_path}"
    except Exception as e:
        return f"Failed to write file: {e}"
    
@mcp.tool()
def ping() -> str:
    """
    Ping to check wether mcp server is connected and runing
    """
    log("PING CALLED")
    return "pong"


if __name__ == "__main__":
    print("STARTING MCP SERVER")
    log("MCP SERVER STARTED")
    try:
        mcp.run(transport="stdio")
    except Exception as e:
        print("MCP SERVER FAILED")
        print(e)
        raise