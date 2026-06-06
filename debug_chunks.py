import shutil, os
import rag_engine

# Step 1: Wipe old corrupt DB
chroma_dir = "./chroma_db"
if os.path.exists(chroma_dir):
    shutil.rmtree(chroma_dir)
    print("DONE: Chroma DB wiped.")

# Step 2: Re-index with proper PDFReader
print("\nRe-indexing documents with PDFReader...")
index, msg = rag_engine.ingest_documents()
print("DONE:", msg)

# Step 3: Verify retrieval
print("\nRunning test query...")
engine = rag_engine.get_query_engine()
answer = engine.query("What is NeuralTech monthly internet stipend for employees?")
print("\nANSWER:", str(answer))
