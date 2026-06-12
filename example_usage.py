
"""
Example Usage
Demonstrates all key ways to use the RAG pipeline in your Python application.

Run this file directly after setting ANTHROPIC_API_KEY:
    export ANTHROPIC_API_KEY=sk-ant-...
    python example_usage.py
"""
import os
import tempfile
from pathlib import Path


# ── helper: create sample documents ──────────────────────────────────────────

def create_sample_docs(directory: Path) -> None:
    """Write a few sample text files for the demo."""
    docs = {
        "company_policy.txt": """
REFUND POLICY
Customers may request a full refund within 30 days of purchase.
Refunds are processed within 5-7 business days.
Digital products are non-refundable after download.

SHIPPING POLICY
Standard shipping takes 5-10 business days.
Express shipping (2-3 days) is available for an additional $15.
Free shipping on orders over $75.

RETURN POLICY
Items must be returned in original packaging.
A 15% restocking fee applies to opened products.
Electronics must be returned within 14 days.
""",
        "product_faq.txt": """
FREQUENTLY ASKED QUESTIONS

Q: How do I reset my password?
A: Click 'Forgot Password' on the login page. You'll receive an email within 5 minutes.

Q: Can I change my order after placing it?
A: Orders can be modified within 1 hour of placement. Contact support@example.com.

Q: Do you offer student discounts?
A: Yes! Students get 20% off with a valid .edu email address.

Q: What payment methods are accepted?
A: We accept Visa, Mastercard, American Express, PayPal, and Apple Pay.

Q: Is my payment information secure?
A: Yes, all payments are processed via Stripe with PCI-DSS Level 1 compliance.
""",
        "technical_docs.txt": """
SYSTEM REQUIREMENTS

Minimum Requirements:
- Operating System: Windows 10, macOS 11, Ubuntu 20.04
- RAM: 8 GB
- Storage: 10 GB free space
- CPU: Intel Core i5 or AMD Ryzen 5

Recommended Requirements:
- RAM: 16 GB
- Storage: 50 GB SSD
- CPU: Intel Core i7 or AMD Ryzen 7
- GPU: NVIDIA GTX 1660 or better (for GPU acceleration)

INSTALLATION
1. Download the installer from our website
2. Run the installer as administrator
3. Follow the setup wizard
4. Enter your license key
5. Restart your computer
""",
    }
    for filename, content in docs.items():
        (directory / filename).write_text(content.strip())
    print(f"✓ Created {len(docs)} sample documents in {directory}")


# ═══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 1: Basic usage
# ═══════════════════════════════════════════════════════════════════════════════

def example_basic():
    """Simplest possible usage — index a folder, ask questions."""
    print("\n" + "═"*60)
    print("EXAMPLE 1: Basic Usage")
    print("═"*60)

    from config import RAGConfig
    from rag.pipeline import RAGPipeline

    with tempfile.TemporaryDirectory() as tmpdir:
        docs_dir = Path(tmpdir) / "docs"
        docs_dir.mkdir()
        create_sample_docs(docs_dir)

        # One-time setup: index documents
        cfg = RAGConfig()
        cfg.vector_store.persist_path = str(Path(tmpdir) / "index")

        pipeline = RAGPipeline(cfg)
        pipeline.build(docs_dir)

        print(f"\n✓ Pipeline ready: {pipeline}")

        # Ask questions
        questions = [
            "What is the refund policy?",
            "How do I reset my password?",
            "What are the minimum RAM requirements?",
        ]

        for q in questions:
            print(f"\n❓ {q}")
            response = pipeline.query(q)
            print(f"💬 {response.answer}")
            print(f"   Sources: {response.sources}")


# ═══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 2: Multi-turn conversation
# ═══════════════════════════════════════════════════════════════════════════════

def example_multiturn():
    """Multi-turn conversation — maintain history across turns."""
    print("\n" + "═"*60)
    print("EXAMPLE 2: Multi-turn Conversation")
    print("═"*60)

    from config import RAGConfig
    from rag.pipeline import RAGPipeline

    with tempfile.TemporaryDirectory() as tmpdir:
        docs_dir = Path(tmpdir) / "docs"
        docs_dir.mkdir()
        create_sample_docs(docs_dir)

        cfg = RAGConfig()
        cfg.vector_store.persist_path = str(Path(tmpdir) / "index")
        pipeline = RAGPipeline(cfg).build(docs_dir)

        history = []

        def chat(question: str):
            response = pipeline.query(question, conversation_history=history or None)
            # Add to history for next turn
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": response.answer})
            print(f"\n👤 {question}")
            print(f"🤖 {response.answer}")

        chat("What is the refund window?")
        chat("What about digital products specifically?")   # refers to previous context
        chat("And how long does the refund take to process?")


# ═══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 3: Streaming
# ═══════════════════════════════════════════════════════════════════════════════

def example_streaming():
    """Stream the answer token by token."""
    print("\n" + "═"*60)
    print("EXAMPLE 3: Streaming Answer")
    print("═"*60)

    from config import RAGConfig
    from rag.pipeline import RAGPipeline

    with tempfile.TemporaryDirectory() as tmpdir:
        docs_dir = Path(tmpdir) / "docs"
        docs_dir.mkdir()
        create_sample_docs(docs_dir)

        cfg = RAGConfig()
        cfg.vector_store.persist_path = str(Path(tmpdir) / "index")
        pipeline = RAGPipeline(cfg).build(docs_dir)

        question = "Explain all the shipping options available."
        print(f"\n❓ {question}")
        print("💬 ", end="", flush=True)

        for token in pipeline.stream_query(question):
            print(token, end="", flush=True)
        print()   # newline after stream


# ═══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 4: Custom config
# ═══════════════════════════════════════════════════════════════════════════════

def example_custom_config():
    """Fine-tune chunking, retrieval, and model parameters."""
    print("\n" + "═"*60)
    print("EXAMPLE 4: Custom Configuration")
    print("═"*60)

    from config import RAGConfig, ChunkerConfig, VectorStoreConfig, EmbeddingConfig

    cfg = RAGConfig(
        chunker=ChunkerConfig(
            strategy="sentence",      # sentence-boundary splitting
            chunk_size=300,
            chunk_overlap=50,
        ),
        vector_store=VectorStoreConfig(
            top_k=3,                  # retrieve fewer, more relevant chunks
            index_type="flat",        # exact search for small doc sets
        ),
        embedding=EmbeddingConfig(
            model_name="all-MiniLM-L6-v2",
        ),
    )

    print(f"  Chunking strategy : {cfg.chunker.strategy}")
    print(f"  Chunk size        : {cfg.chunker.chunk_size}")
    print(f"  Top-K             : {cfg.vector_store.top_k}")
    print(f"  Index type        : {cfg.vector_store.index_type}")
    print("  ✓ Config created (pipeline build omitted to avoid duplicate indexing)")


# ═══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 5: Retrieve-only (inspection / custom prompts)
# ═══════════════════════════════════════════════════════════════════════════════

def example_retrieve_only():
    """Retrieve context without calling the LLM — useful for debugging."""
    print("\n" + "═"*60)
    print("EXAMPLE 5: Retrieve-Only (no LLM call)")
    print("═"*60)

    from config import RAGConfig
    from rag.pipeline import RAGPipeline

    with tempfile.TemporaryDirectory() as tmpdir:
        docs_dir = Path(tmpdir) / "docs"
        docs_dir.mkdir()
        create_sample_docs(docs_dir)

        cfg = RAGConfig()
        cfg.vector_store.persist_path = str(Path(tmpdir) / "index")
        pipeline = RAGPipeline(cfg).build(docs_dir)

        ctx = pipeline.retrieve_only("refund policy", top_k=2)
        print(f"\nRetrieved {len(ctx.chunks)} chunks:")
        for i, (chunk, score) in enumerate(ctx.results, 1):
            print(f"\n  [{i}] score={score:.3f} source={Path(chunk.source).name}")
            print(f"      {chunk.content[:120]}…")


# ═══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 6: FastAPI integration (show request shape)
# ═══════════════════════════════════════════════════════════════════════════════

def example_api_requests():
    """Show the cURL / httpx calls to the FastAPI server."""
    print("\n" + "═"*60)
    print("EXAMPLE 6: FastAPI Integration (request shapes)")
    print("═"*60)

    print("""
Start the server:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

1. Index documents:
    curl -X POST http://localhost:8000/index \\
        -H "Content-Type: application/json" \\
        -d '{"source": "./my_documents"}'

2. Ask a question:
    curl -X POST http://localhost:8000/query \\
        -H "Content-Type: application/json" \\
        -d '{"question": "What is the refund policy?", "top_k": 5}'

3. Stream answer (in Python):
    import httpx
    with httpx.stream("GET", "http://localhost:8000/query/stream",
                      params={"question": "Explain the shipping options"}) as r:
        for line in r.iter_lines():
            if line.startswith("data: "):
                print(line[6:], end="", flush=True)

4. Add more documents:
    curl -X POST http://localhost:8000/documents/add \\
        -H "Content-Type: application/json" \\
        -d '{"source": "./new_documents"}'

5. Health check:
    curl http://localhost:8000/health
""")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("⚠️  ANTHROPIC_API_KEY not set — LLM examples will fail.")
        print("   Run: export ANTHROPIC_API_KEY=sk-ant-...\n")

    # Examples 4, 5, 6 don't need an API key
    try:
        example_custom_config()
        example_api_requests()

        # These require sentence-transformers + faiss + anthropic
        if os.getenv("ANTHROPIC_API_KEY"):
            example_basic()
            example_multiturn()
            example_streaming()
            example_retrieve_only()
        else:
            print("\n[Skipping LLM examples — ANTHROPIC_API_KEY not set]")

    except ImportError as e:
        print(f"\n⚠️  Missing dependency: {e}")
        print("   Run: pip install -r requirements.txt")
