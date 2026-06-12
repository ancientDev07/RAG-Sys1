"""
run.py  —  One file to run your entire RAG system on a PDF folder.

Usage
-----
    python run.py                         # uses ./docs folder by default
    python run.py --docs ./my_pdfs        # custom folder
    python run.py --docs ./my_pdfs --rebuild   # force re-index
    python run.py --api                   # start REST API instead of chat

What happens
------------
  1. Checks Ollama is running + models are pulled
  2. Loads every PDF (+ TXT/DOCX) from the docs folder
  3. Cleans + structures text (removes noise, page numbers, headers)
  4. Chunks into ~512-char pieces with overlap
  5. Embeds with nomic-embed-text (Ollama, no HuggingFace needed)
  6. Stores in FAISS vector index (saved to ./rag_index/)
  7. Opens an interactive Q&A chat loop
"""

import argparse
import os
import sys
import time
from pathlib import Path


# ── colour helpers ────────────────────────────────────────────────────────────
def _c(code, text): return f"\033[{code}m{text}\033[0m"
GREEN  = lambda t: _c("92", t)
YELLOW = lambda t: _c("93", t)
CYAN   = lambda t: _c("96", t)
RED    = lambda t: _c("91", t)
BOLD   = lambda t: _c("1",  t)
DIM    = lambda t: _c("2",  t)


# ── preflight checks ──────────────────────────────────────────────────────────

def check_ollama_running(base_url: str = "http://localhost:11434") -> bool:
    try:
        import urllib.request
        urllib.request.urlopen(f"{base_url}/api/tags", timeout=3)
        return True
    except Exception:
        return False


def check_model_pulled(model: str, base_url: str = "http://localhost:11434") -> bool:
    try:
        import json, urllib.request
        resp = urllib.request.urlopen(f"{base_url}/api/tags", timeout=3)
        data = json.loads(resp.read())
        names = [m.get("name", "") for m in data.get("models", [])]
        # match on base name (ignore :latest suffix)
        base = model.split(":")[0]
        return any(base in n for n in names)
    except Exception:
        return False


def preflight(llm_model: str, embed_model: str, base_url: str):
    print(BOLD("\n🔍 Preflight checks"))

    # Ollama server
    if check_ollama_running(base_url):
        print(f"  {GREEN('✓')} Ollama server running at {base_url}")
    else:
        print(f"  {RED('✗')} Ollama server not running!")
        print(f"\n  {YELLOW('Fix:')} Open a new terminal and run:")
        print(f"      ollama serve\n")
        sys.exit(1)

    # LLM model
    if check_model_pulled(llm_model, base_url):
        print(f"  {GREEN('✓')} LLM model ready: {llm_model}")
    else:
        print(f"  {YELLOW('↓')} Pulling LLM model: {llm_model}  (this may take a few minutes)")
        os.system(f"ollama pull {llm_model}")

    # Embedding model
    if check_model_pulled(embed_model, base_url):
        print(f"  {GREEN('✓')} Embedding model ready: {embed_model}")
    else:
        print(f"  {YELLOW('↓')} Pulling embedding model: {embed_model}")
        os.system(f"ollama pull {embed_model}")

    print()


# ── document check ────────────────────────────────────────────────────────────

def check_docs_folder(docs_dir: Path):
    if not docs_dir.exists():
        print(f"  {RED('✗')} Docs folder not found: {docs_dir}")
        print(f"\n  {YELLOW('Fix:')} Create the folder and add your PDFs:")
        print(f"      mkdir {docs_dir}")
        print(f"      cp your_file.pdf {docs_dir}/\n")
        sys.exit(1)

    exts = (".pdf", ".txt", ".docx", ".md", ".csv", ".json")
    files = [f for f in docs_dir.rglob("*") if f.suffix.lower() in exts]

    if not files:
        print(f"  {RED('✗')} No supported files found in {docs_dir}")
        print(f"      Supported: {', '.join(exts)}\n")
        sys.exit(1)

    print(BOLD("📁 Documents found:"))
    for f in sorted(files):
        size = f.stat().st_size
        size_str = f"{size/1024:.0f} KB" if size < 1_048_576 else f"{size/1_048_576:.1f} MB"
        print(f"  {CYAN('•')} {f.name:<40} {DIM(size_str)}")
    print(f"  {DIM(f'Total: {len(files)} file(s)')}\n")
    return files


# ── interactive chat loop ─────────────────────────────────────────────────────

def chat_loop(pipeline):
    print(BOLD("💬 Chat with your documents"))
    print(DIM("  Type your question and press Enter."))
    print(DIM("  Commands: 'quit' to exit | 'sources' to see last sources | 'rebuild' to re-index\n"))

    last_sources = []
    history = []

    while True:
        try:
            query = input(f"{CYAN('You')} › ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM('Goodbye!')}")
            break

        if not query:
            continue

        cmd = query.lower()

        if cmd in ("quit", "exit", "q"):
            print(DIM("Goodbye!"))
            break

        if cmd == "sources":
            if last_sources:
                print(f"\n{DIM('Last answer came from:')}")
                for s in last_sources:
                    print(f"  {CYAN('•')} {s}")
            else:
                print(DIM("  (no previous answer yet)"))
            print()
            continue

        if cmd == "rebuild":
            print(DIM("  Re-indexing documents..."))
            pipeline.build(pipeline._docs_dir, force_rebuild=True)
            print(GREEN("  ✓ Index rebuilt\n"))
            continue

        # Query
        print(f"{YELLOW('RAG')} › ", end="", flush=True)
        t0 = time.time()

        try:
            # Streaming response
            full_answer = ""
            for token in pipeline.stream_query(query, conversation_history=history or None):
                print(token, end="", flush=True)
                full_answer += token

            elapsed = time.time() - t0
            ctx = pipeline.retrieve_only(query)
            last_sources = ctx.sources

            print(f"\n{DIM(f'  ({elapsed:.1f}s | sources: {', '.join(last_sources) if last_sources else 'none'})')}\n")

            # Keep last 6 turns in history (3 exchanges)
            history.append({"role": "user",      "content": query})
            history.append({"role": "assistant",  "content": full_answer})
            if len(history) > 12:
                history = history[-12:]

        except Exception as e:
            print(f"\n{RED(f'Error: {e}')}\n")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run RAG on a folder of PDFs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py                          # chat mode, ./docs folder
  python run.py --docs ./reports         # custom docs folder
  python run.py --docs ./reports --rebuild  # force re-index
  python run.py --api --port 8000        # start REST API
  python run.py --llm gemma3:12b         # use larger model
        """,
    )
    parser.add_argument("--docs",    default="./docs",                  help="Folder containing PDFs (default: ./docs)")
    parser.add_argument("--index",   default="./rag_index",             help="Where to save the FAISS index (default: ./rag_index)")
    # parser.add_argument("--llm",     default="gemma4:latest",           help="Ollama LLM model (default: gemma4:latest)")
    parser.add_argument("--llm",     default="gemma4:e2b",           help="Ollama LLM model (default: gemma4:e2b)")
    parser.add_argument("--embed",   default="nomic-embed-text",        help="Ollama embedding model (default: nomic-embed-text)")
    parser.add_argument("--ollama",  default="http://localhost:11434",  help="Ollama server URL")
    parser.add_argument("--rebuild", action="store_true",               help="Force re-index even if index exists")
    parser.add_argument("--api",     action="store_true",               help="Start FastAPI server instead of chat")
    parser.add_argument("--port",    default=8000, type=int,            help="API server port (default: 8000)")
    parser.add_argument("--topk",    default=8,    type=int,            help="Chunks to retrieve per query (default: 5)")
    args = parser.parse_args()

    docs_dir = Path(args.docs)

    print(BOLD("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"))
    print(BOLD(" RAG System — PDF Reader"))
    print(BOLD("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"))
    print(f"  Docs folder  : {CYAN(str(docs_dir.resolve()))}")
    print(f"  Index path   : {CYAN(args.index)}")
    print(f"  LLM model    : {CYAN(args.llm)}")
    print(f"  Embed model  : {CYAN(args.embed)}")
    print(f"  Ollama URL   : {CYAN(args.ollama)}")
    print()

    # 1. Preflight
    preflight(args.llm, args.embed, args.ollama)

    # 2. Check docs folder
    check_docs_folder(docs_dir)

    # 3. Build pipeline
    try:
        from config import RAGConfig, EmbeddingConfig, GeneratorConfig, VectorStoreConfig
        from rag.pipeline import RAGPipeline
    except ImportError as e:
        print(RED(f"Import error: {e}"))
        print(YELLOW("Make sure you're inside the rag_system/ folder and deps are installed."))
        sys.exit(1)

    cfg = RAGConfig(
        embedding=EmbeddingConfig(
            provider="ollama",
            ollama_model=args.embed,
            ollama_base_url=args.ollama,
        ),
        generator=GeneratorConfig(
            provider="ollama",
            ollama_model=args.llm,
            ollama_base_url=args.ollama,
        ),
        vector_store=VectorStoreConfig(
            persist_path=args.index,
            top_k=args.topk,
        ),
        preprocess_format="markdown",
    )

    pipeline = RAGPipeline(cfg)
    pipeline._docs_dir = docs_dir  # store for 'rebuild' command in chat

    # 4. Index
    from rag.vector_store import VectorStore
    if args.rebuild or not VectorStore.exists(args.index):
        print(BOLD("⚙️  Indexing documents..."))
        print(DIM("  Step 1/4  Loading files"))
        pipeline.build(docs_dir, force_rebuild=args.rebuild)
        print(GREEN(f"\n  ✓ Indexed {pipeline.chunk_count} chunks\n"))
    else:
        print(BOLD("⚡ Loading saved index..."))
        pipeline.build(docs_dir, force_rebuild=False)
        print(GREEN(f"  ✓ Loaded {pipeline.chunk_count} chunks from {args.index}\n"))

    print(DIM(f"  Pipeline: {pipeline}\n"))

    # 5. Run
    if args.api:
        print(BOLD(f"🌐 Starting API server on port {args.port}..."))
        print(DIM(f"  Docs: http://localhost:{args.port}/docs"))
        print(DIM(f"  Health: http://localhost:{args.port}/health\n"))
        import uvicorn
        import api as api_module
        api_module._pipeline = pipeline
        uvicorn.run(api_module.app, host="0.0.0.0", port=args.port)
    else:
        chat_loop(pipeline)


if __name__ == "__main__":
    main()