#!/bin/bash

# Meeting Minutes system setup for Linux/macOS
echo "Setting up Meeting Minutes system..."

# Check if running on Linux/macOS
if [[ "$OSTYPE" != "linux-gnu"* ]] && [[ "$OSTYPE" != "darwin"* ]]; then
    echo "This script is for Linux/macOS. Use setup.bat for Windows."
    exit 1
fi

# Check for required system packages
echo "Checking system dependencies..."

if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    # Linux checks
    if ! python3 -c "import venv" 2>/dev/null; then
        echo "ERROR: python3-venv not found. Please install with:"
        if command -v apt-get &> /dev/null; then
            echo "  sudo apt-get install python3-venv python3-dev"
        elif command -v yum &> /dev/null; then
            echo "  sudo yum install python3-devel"
        fi
        exit 1
    fi
    
    if ! command -v ffmpeg &> /dev/null; then
        echo "WARNING: FFmpeg not found. Install with:"
        if command -v apt-get &> /dev/null; then
            echo "  sudo apt-get install ffmpeg"
        elif command -v yum &> /dev/null; then
            echo "  sudo yum install ffmpeg"
        fi
    fi
    
    if ! command -v ollama &> /dev/null; then
        echo "WARNING: Ollama not found (optional for local LLM summarization)."
        echo "To install Ollama, visit: https://ollama.ai/download"
    fi
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Ask about CUDA PyTorch
echo
read -p "Install CUDA version of PyTorch? (y/N): " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Installing CUDA version of PyTorch..."
    pip uninstall torch torchvision torchaudio -y
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
fi

# Force reinstall typing-extensions to avoid conflicts
echo "Fixing potential library conflicts..."
pip install typing-extensions==4.12.2 --force-reinstall

# Speaker diarization setup
echo
echo "Checking for speaker diarization support..."
python scripts/download_speaker_model.py


echo
echo "Setup complete!"
echo "To activate the environment, run: source venv/bin/activate"