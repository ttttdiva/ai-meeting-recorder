#!/usr/bin/env python3
"""
話者識別モデルのダウンロードスクリプト
"""

import os
import sys
from pathlib import Path

# プロジェクトのルートディレクトリをPythonパスに追加
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def download_speaker_diarization_model():
    """話者識別モデルをダウンロード"""
    try:
        from pyannote.audio import Pipeline
        import torch
    except ImportError:
        print("Error: pyannote.audio is not installed.")
        print("Please run: pip install pyannote.audio==3.3.2")
        return False
    
    # 既存のトークンをチェック
    hf_token = os.environ.get('HF_TOKEN', '').strip()
    
    if not hf_token:
        print("\n=== Speaker Diarization Model Download ===")
        print("To use speaker diarization, you need a HuggingFace token.")
        print("\nRequired steps:")
        print("1. Create account at: https://huggingface.co/join")
        print("2. Accept terms for ALL required models:")
        print("   - https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("   - https://huggingface.co/pyannote/segmentation-3.0")
        print("   - https://huggingface.co/pyannote/embedding")
        print("3. Create token at: https://huggingface.co/settings/tokens")
        print("\nNote: Leave empty to skip speaker diarization setup.")
        
        hf_token = input("\nEnter your HuggingFace token (or press Enter to skip): ").strip()
        
        if not hf_token:
            print("\nSkipping speaker diarization setup.")
            print("To enable speaker diarization later, set HF_TOKEN environment variable.")
            return False
    
    print("\nDownloading speaker diarization models...")
    print("This may take a few minutes on first run...")
    
    # 環境変数を一時的に設定
    os.environ['HF_TOKEN'] = hf_token
    
    try:
        # パイプラインを初期化（これによりモデルがダウンロードされる）
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token
        )
        
        print("\n✅ Speaker diarization models downloaded successfully!")
        print("\nTo use this feature:")
        print("1. Set environment variable: HF_TOKEN=" + hf_token)
        print("2. Set in config.yaml: enable_speaker_diarization: True")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error downloading model: {e}")
        print("\nMake sure you have accepted the terms for ALL these models:")
        print("- https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("- https://huggingface.co/pyannote/segmentation-3.0") 
        print("- https://huggingface.co/pyannote/embedding")
        
        return False


if __name__ == "__main__":
    success = download_speaker_diarization_model()
    sys.exit(0 if success else 1)