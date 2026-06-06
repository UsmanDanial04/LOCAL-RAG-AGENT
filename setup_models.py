import subprocess
import sys
import os
import urllib.request
import json
import time

OLLAMA_EXE = os.path.join(os.environ.get("LOCALAPPDATA", ""), r"Programs\Ollama\ollama.exe")
OLLAMA_URL = "http://localhost:11434"

def find_ollama():
    """Find the path to the Ollama executable."""
    if os.path.exists(OLLAMA_EXE):
        return OLLAMA_EXE
    
    # Try system PATH fallback
    try:
        subprocess.run(["ollama", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return "ollama"
    except (subprocess.SubprocessError, FileNotFoundError):
        pass
        
    print("Error: Could not locate ollama.exe in system PATH or default local user path.")
    print(f"Looked at: {OLLAMA_EXE}")
    sys.exit(1)

def is_ollama_running():
    """Check if the local Ollama API server is active."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as response:
            return response.status == 200
    except Exception:
        return False

def start_ollama(ollama_path):
    """Attempt to start the Ollama server if it is not active."""
    print("Ollama service is not running. Attempting to start it...")
    try:
        # Start Ollama in background
        subprocess.Popen([ollama_path, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Wait up to 10 seconds for it to start
        for i in range(10):
            print(f"Waiting for Ollama to start... ({i+1}/10)")
            time.sleep(1)
            if is_ollama_running():
                print("Ollama service started successfully.")
                return True
    except Exception as e:
        print(f"Failed to start Ollama process: {e}")
    return False

def get_installed_models():
    """Retrieve list of locally installed Ollama models."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags") as response:
            data = json.loads(response.read().decode())
            return [model['name'] for model in data.get('models', [])]
    except Exception as e:
        print(f"Error checking models: {e}")
        return []

def pull_model(ollama_path, model_name):
    """Pull an Ollama model using the CLI and stream the progress."""
    print(f"\n--- Pulling model: {model_name} ---")
    try:
        process = subprocess.Popen(
            [ollama_path, "pull", model_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="ignore",
            bufsize=1
        )
        
        # Stream the output line-by-line
        for line in process.stdout:
            # Safely encode/decode to console encoding to prevent crash on Unicode progress bars
            safe_line = line.encode(sys.stdout.encoding or 'utf-8', errors='replace').decode(sys.stdout.encoding or 'utf-8')
            print(safe_line.strip(), flush=True)
            
        process.wait()
        if process.returncode == 0:
            print(f"Successfully pulled {model_name}.")
            return True
        else:
            print(f"Failed to pull {model_name}. Exit code: {process.returncode}")
            return False
    except Exception as e:
        print(f"Exception while pulling {model_name}: {e}")
        return False

def main():
    ollama_path = find_ollama()
    print(f"Using Ollama executable: {ollama_path}")
    
    if not is_ollama_running():
        if not start_ollama(ollama_path):
            print("Error: Could not connect to Ollama. Please start Ollama manually and try again.")
            sys.exit(1)
            
    installed_models = get_installed_models()
    print(f"Installed models: {installed_models}")
    
    # We want llama3.2 and nomic-embed-text
    # Note: tag name might contain ':latest' or ':3b', etc.
    required_models = ["llama3.2", "nomic-embed-text"]
    
    for model in required_models:
        # Check if the model is installed (lenient substring matching)
        installed = False
        for inst_model in installed_models:
            if model in inst_model:
                installed = True
                print(f"Model '{model}' is already installed ({inst_model}).")
                break
                
        if not installed:
            success = pull_model(ollama_path, model)
            if not success:
                print(f"Warning: Failed to auto-pull {model}. You can try running: ollama pull {model}")

if __name__ == "__main__":
    main()
