@echo off
py -m venv venv
call venv\Scripts\activate

pip install -r requirements.txt

echo.
choice /C YN /M "Install CUDA version of PyTorch? (Y/N)"

if %ERRORLEVEL%==1 (
    pip uninstall torch torchvision torchaudio -y
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
)

pip install typing-extensions==4.12.2 --force-reinstall

echo.
echo Checking for speaker diarization support...
python scripts/download_speaker_model.py

echo.
where ollama >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo WARNING: Ollama not found ^(optional for local LLM summarization^).
    echo To install Ollama, visit: https://ollama.ai/download
    echo.
)


echo.
echo Setup complete!
pause