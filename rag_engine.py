import os
import chromadb
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
    load_index_from_storage
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.readers.file import PDFReader

# Global settings configuration
def configure_settings():
    """Configure LlamaIndex global settings for local Ollama."""
    # Use Llama 3.2 (3B) for generation with limited context window to prevent memory crashes
    Settings.llm = Ollama(
        model="llama3.2", 
        base_url="http://localhost:11434", 
        request_timeout=120.0,
        context_window=4096,
        additional_kwargs={"num_ctx": 4096}
    )
    # Use Nomic Embed Text for embedding vectors
    Settings.embed_model = OllamaEmbedding(
        model_name="nomic-embed-text",
        base_url="http://localhost:11434"
    )
    # Default chunk settings for RAG performance
    Settings.chunk_size = 512
    Settings.chunk_overlap = 50

# Ensure data directory exists
DATA_DIR = "./data"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "rag_agent_collection"

def init_vector_store():
    """Initialize persistent ChromaDB client and LlamaIndex storage context."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    db = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return chroma_collection, storage_context

def get_indexed_document_count(chroma_collection):
    """Return the number of vectors stored in the Chroma DB collection."""
    try:
        return chroma_collection.count()
    except Exception:
        return 0

def ingest_documents(data_dir=DATA_DIR):
    """Read files from data directory and index them into ChromaDB."""
    configure_settings()
    _, storage_context = init_vector_store()
    
    # Read files
    if not os.path.exists(data_dir) or len(os.listdir(data_dir)) == 0:
        return None, "No files found in the data directory to index."
        
    try:
        # Explicitly wire PDFReader so LlamaIndex extracts real text (not raw binary streams)
        file_extractor = {".pdf": PDFReader()}
        documents = SimpleDirectoryReader(
            data_dir,
            file_extractor=file_extractor
        ).load_data()
        if not documents:
            return None, "No readable documents found."

        doc_count = len(documents)
        # Create vector index (which saves chunks to Chroma DB via storage_context)
        index = VectorStoreIndex.from_documents(
            documents, 
            storage_context=storage_context,
            show_progress=True
        )
        return index, f"Successfully indexed {doc_count} document pages."
    except Exception as e:
        return None, f"Error indexing documents: {str(e)}"

def get_index():
    """Retrieve existing index from persistent store."""
    configure_settings()
    chroma_collection, storage_context = init_vector_store()
    
    count = get_indexed_document_count(chroma_collection)
    if count == 0:
        return None
        
    try:
        # Re-load index from existing vector store
        index = VectorStoreIndex.from_vector_store(
            storage_context.vector_store,
            storage_context=storage_context
        )
        return index
    except Exception as e:
        print(f"Error loading index: {e}")
        return None

def get_query_engine():
    """Get the standard query engine for single-turn Q&A."""
    index = get_index()
    if index is None:
        return None
    return index.as_query_engine(similarity_top_k=3)

def get_chat_engine():
    """Get a chat engine for conversational (multi-turn) interactions."""
    index = get_index()
    if index is None:
        return None
    # 'context' mode injects relevant retrieved chunks into system prompt
    return index.as_chat_engine(
        chat_mode="context", 
        similarity_top_k=3,
        system_prompt=(
            "You are a helpful local RAG Assistant. "
            "Answer the user's questions truthfully and concisely using the provided context. "
            "If the answer is not in the context, state that you do not know. "
            "Always cite the source files when providing information."
        )
    )

def clear_vector_store():
    """Clear all vectorized documents from ChromaDB client by removing the storage folder."""
    import shutil
    if os.path.exists(CHROMA_DIR):
        try:
            shutil.rmtree(CHROMA_DIR)
        except Exception as e:
            print(f"Error removing chroma directory: {e}")
    # Re-initialize the vector store collection
    init_vector_store()
