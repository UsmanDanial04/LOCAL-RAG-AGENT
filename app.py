import streamlit as st
import os
import time
import shutil
from rag_engine import (
    ingest_documents, 
    get_chat_engine, 
    get_indexed_document_count, 
    init_vector_store, 
    clear_vector_store,
    DATA_DIR
)

# Set page config with modern emojis and layout
st.set_page_config(
    page_title="Local RAG Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium UI styling injection (Glassmorphism & Cyberpunk-Neon vibes)
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">

<style>
    /* Global Styles */
    .stApp {
        background: radial-gradient(circle at 50% 50%, #0F172A 0%, #020617 100%);
        color: #E2E8F0;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Headers */
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 3rem;
        background: linear-gradient(135deg, #38BDF8 0%, #818CF8 50%, #C084FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
        letter-spacing: -0.05em;
    }
    
    .subtitle {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 400;
        color: #94A3B8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .sidebar-header {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        background: linear-gradient(90deg, #38BDF8 0%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.5rem;
        margin-bottom: 0.5rem;
    }

    /* Cards and Containers */
    .status-card {
        background: rgba(30, 41, 59, 0.45);
        border-radius: 16px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(16px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
        margin-bottom: 20px;
    }
    
    .source-box {
        background-color: rgba(15, 23, 42, 0.6);
        border-left: 4px solid #818CF8;
        padding: 12px 16px;
        margin: 8px 0px;
        border-radius: 4px 12px 12px 4px;
        font-size: 0.9rem;
        border-top: 1px solid rgba(255, 255, 255, 0.04);
        border-right: 1px solid rgba(255, 255, 255, 0.04);
        border-bottom: 1px solid rgba(255, 255, 255, 0.04);
    }
    
    /* Glowing Indicator */
    .pulse-glow {
        display: inline-block;
        width: 10px;
        height: 10px;
        background-color: #10B981;
        border-radius: 50%;
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
        animation: pulse 2s infinite;
        margin-right: 8px;
        vertical-align: middle;
    }
    .pulse-glow-empty {
        display: inline-block;
        width: 10px;
        height: 10px;
        background-color: #F59E0B;
        border-radius: 50%;
        box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7);
        animation: pulse-empty 2s infinite;
        margin-right: 8px;
        vertical-align: middle;
    }
    
    @keyframes pulse {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    @keyframes pulse-empty {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(245, 158, 11, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(245, 158, 11, 0); }
    }

    /* Streamlit UI custom adjustments */
    [data-testid="stSidebar"] {
        background-color: #030712 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
    }
    
    /* Button Transitions */
    .stButton>button {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.2) 0%, rgba(129, 140, 248, 0.2) 100%) !important;
        border: 1px solid rgba(129, 140, 248, 0.4) !important;
        color: #E2E8F0 !important;
        border-radius: 10px !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 600 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #38BDF8 0%, #818CF8 100%) !important;
        border: 1px solid #818CF8 !important;
        color: #FFFFFF !important;
        transform: translateY(-2px) !important;
        box-shadow: 0px 8px 20px rgba(129, 140, 248, 0.35) !important;
    }
    
    /* Native Chat Customizations */
    [data-testid="stChatMessage"] {
        background-color: rgba(30, 41, 59, 0.3) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 16px !important;
        padding: 16px 20px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = None
if "db_count" not in st.session_state:
    st.session_state.db_count = 0

# Helper function to refresh engine and database counts
def refresh_agent():
    try:
        chroma_collection, _ = init_vector_store()
        st.session_state.db_count = get_indexed_document_count(chroma_collection)
        if st.session_state.db_count > 0:
            st.session_state.chat_engine = get_chat_engine()
        else:
            st.session_state.chat_engine = None
    except Exception as e:
        st.error(f"Error loading vector store: {e}")

# Initial load
if st.session_state.chat_engine is None and st.session_state.db_count == 0:
    refresh_agent()

# --- SIDEBAR PANEL ---
with st.sidebar:
    st.markdown("<h2 class='sidebar-header'>🧠 RAG Control</h2>", unsafe_allow_html=True)
    st.write("Secure local RAG agent running privately on Llama 3.2 & Nomic Embed.")
    
    st.markdown("<hr style='border-color: rgba(255,255,255,0.06)'/>", unsafe_allow_html=True)
    
    # DB Status Panel
    st.markdown("### 📊 Database Status")
    
    status_html = ""
    if st.session_state.db_count > 0:
        status_html = "<span class='pulse-glow'></span><b>Ready</b>"
    else:
        status_html = "<span class='pulse-glow-empty'></span><b>Missing Data</b>"
        
    st.markdown(f"""
    <div class='status-card'>
        <b>Indexed Vectors:</b> {st.session_state.db_count}<br/>
        <b>LLM Engine:</b> Llama 3.2 (Local)<br/>
        <b>Embedding:</b> Nomic Embed (Local)<br/>
        <b>Status:</b> {status_html}
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<hr style='border-color: rgba(255,255,255,0.06)'/>", unsafe_allow_html=True)
    
    # Document Upload Section
    st.markdown("### 📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload files (PDF, TXT, DOCX, etc.)", 
        accept_multiple_files=True,
        type=["pdf", "txt", "docx", "csv", "md"],
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        if st.button("📁 Process and Index Files", use_container_width=True):
            with st.spinner("Writing files and updating database..."):
                # Make sure DATA_DIR exists
                if not os.path.exists(DATA_DIR):
                    os.makedirs(DATA_DIR)
                
                # Save uploaded files to data directory
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(DATA_DIR, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                
                # Ingest & Rebuild index
                index, message = ingest_documents()
                if index:
                    st.success(message)
                    time.sleep(1)
                    refresh_agent()
                    st.rerun()
                else:
                    st.error(message)

    # Action buttons
    st.markdown("### ⚙️ Database Tools")
    
    if st.session_state.db_count > 0:
        if st.button("🔄 Sync & Refresh Index", use_container_width=True):
            refresh_agent()
            st.success("Chat engine refreshed!")
            st.rerun()
            
    # Wipe & Reindex Button (Fixes corrupted index files)
    if st.button("🗑️ Wipe Database Cache & Re-index", use_container_width=True):
        with st.spinner("Flushing vector cache and reprocessing documents..."):
            # Clear vector database
            clear_vector_store()
            
            # Check if there are documents in the data folder to re-index
            if os.path.exists(DATA_DIR) and len(os.listdir(DATA_DIR)) > 0:
                index, message = ingest_documents()
                if index:
                    st.success("Cleaned and successfully re-indexed documents!")
                else:
                    st.warning("Database cleared, but re-indexing failed: " + message)
            else:
                st.success("Database cache cleared successfully!")
                
            time.sleep(1)
            refresh_agent()
            st.rerun()

# --- MAIN PAGE PANEL ---
st.markdown("<h1 class='main-title'>Local RAG Agent</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Chat with your files securely and privately • Fully Offline</div>", unsafe_allow_html=True)

# Check if knowledge base is empty
if st.session_state.db_count == 0:
    st.markdown("<br/>", unsafe_allow_html=True)
    st.info("👋 Welcome! To get started, please upload some documents in the **Control Panel** on the left and click **Process and Index Files**.")
    
    st.markdown("### 💡 How it works:")
    cols = st.columns(3)
    with cols[0]:
        st.markdown("<div class='status-card'><h4>1. Ingest Documents</h4>Upload files. They are saved securely in your project's local folders.</div>", unsafe_allow_html=True)
    with cols[1]:
        st.markdown("<div class='status-card'><h4>2. Vector Indexing</h4>The embedding engine vectorizes text and stores them in local ChromaDB.</div>", unsafe_allow_html=True)
    with cols[2]:
        st.markdown("<div class='status-card'><h4>3. Secure Chat</h4>Ask questions; the local Llama 3.2 model synthesizes context with references.</div>", unsafe_allow_html=True)
        
else:
    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Display source files if present
            if msg.get("sources"):
                with st.expander("📚 View Retrieval Sources"):
                    for src in msg["sources"]:
                        st.markdown(f"**Source File:** `{src['file_name']}` (Similarity score: `{src['score']:.3f}`)")
                        st.markdown(f"<div class='source-box'>{src['text']}</div>", unsafe_allow_html=True)

    # Chat Input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to state & display
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        # Generate Assistant response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            try:
                # Use LlamaIndex streaming chat
                chat_engine = st.session_state.chat_engine
                
                # Check connection to Ollama beforehand
                with st.spinner("Thinking..."):
                    streaming_response = chat_engine.stream_chat(prompt)
                
                # Stream the response
                for token in streaming_response.response_gen:
                    full_response += token
                    response_placeholder.markdown(full_response + "▌")
                response_placeholder.markdown(full_response)
                
                # Extract sources
                sources = []
                if hasattr(streaming_response, "source_nodes"):
                    for node in streaming_response.source_nodes:
                        metadata = node.node.metadata
                        file_name = metadata.get("file_name", "Unknown File")
                        # Include text and score
                        sources.append({
                            "file_name": file_name,
                            "text": node.node.text,
                            "score": node.score or 0.0
                        })
                
                # Save assistant message to state
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": full_response,
                    "sources": sources
                })
                
                # Show sources immediately under the streamed response
                if sources:
                    with st.expander("📚 View Retrieval Sources"):
                        for src in sources:
                            st.markdown(f"**Source File:** `{src['file_name']}` (Similarity score: `{src['score']:.3f}`)")
                            st.markdown(f"<div class='source-box'>{src['text']}</div>", unsafe_allow_html=True)
                            
            except Exception as e:
                st.error(f"Error querying local RAG engine: {e}")
                st.warning("Make sure Ollama is running and Llama 3.2 is active. You can run `python setup_models.py` to check.")
