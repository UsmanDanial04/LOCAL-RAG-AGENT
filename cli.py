import sys
import os
import argparse
from rag_engine import (
    ingest_documents,
    get_chat_engine,
    init_vector_store,
    get_indexed_document_count,
    DATA_DIR
)

def run_ingest():
    """Run document ingestion."""
    print(f"Checking for documents in '{DATA_DIR}'...")
    if not os.path.exists(DATA_DIR) or len(os.listdir(DATA_DIR)) == 0:
        print(f"Error: The data directory '{DATA_DIR}' is empty.")
        print("Please place text, markdown, or PDF documents there first.")
        return False
        
    print("Ingesting documents and updating vector store...")
    index, message = ingest_documents()
    if index:
        print(f"Success: {message}")
        return True
    else:
        print(f"Failed: {message}")
        return False

def run_chat():
    """Run the interactive chat loop."""
    chroma_collection, _ = init_vector_store()
    count = get_indexed_document_count(chroma_collection)
    
    if count == 0:
        print("--- Database Empty ---")
        print(f"No documents have been indexed yet. Please place documents in '{DATA_DIR}' and run:")
        print("  python cli.py --ingest")
        return

    print("Loading RAG Chat Engine (Llama 3.2 + Nomic Embed)...")
    chat_engine = get_chat_engine()
    if not chat_engine:
        print("Error: Could not load the chat engine. Check if Ollama is running and models are installed.")
        return
        
    print("\n==================================================")
    print("🤖 Local RAG Agent Chat Connected")
    print("Type your message and press Enter.")
    print("Type 'exit', 'quit', or 'q' to end the session.")
    print("==================================================\n")
    
    while True:
        try:
            prompt = input("👤 You: ").strip()
            if not prompt:
                continue
            if prompt.lower() in ['exit', 'quit', 'q']:
                print("Ending chat session. Goodbye!")
                break
                
            print("🤖 Agent: thinking...", end="\r")
            
            # Use streaming chat to print tokens in real time
            response = chat_engine.stream_chat(prompt)
            print("🤖 Agent: ", end="", flush=True)
            
            for token in response.response_gen:
                print(token, end="", flush=True)
            print() # new line
            
            # Print sources
            if hasattr(response, "source_nodes") and response.source_nodes:
                print("\n📚 Sources:")
                seen_sources = set()
                for node in response.source_nodes:
                    file_name = node.node.metadata.get("file_name", "Unknown File")
                    score = node.score or 0.0
                    source_key = (file_name, round(score, 3))
                    if source_key not in seen_sources:
                        seen_sources.add(source_key)
                        print(f"  - {file_name} (Similarity Score: {score:.3f})")
            print() # trailing empty line
            
        except KeyboardInterrupt:
            print("\nEnding chat session. Goodbye!")
            break
        except Exception as e:
            print(f"\nError occurred: {e}")
            print("Ensure Ollama is running and start the app again.\n")

def main():
    parser = argparse.ArgumentParser(description="Local RAG Agent Command Line Tool")
    parser.add_argument("--ingest", action="store_true", help="Ingest files in the ./data directory")
    parser.add_argument("--chat", action="store_true", default=True, help="Start interactive chat loop (default)")
    
    # If no arguments provided, default behavior is depending on files or start chat
    args = parser.parse_args()
    
    # Run based on arguments
    if args.ingest:
        run_ingest()
    else:
        # Check if argument is explicitly ingest or if default chat was hit
        # If the user ran python cli.py, start chat
        run_chat()

if __name__ == "__main__":
    main()
