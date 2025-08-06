#!/usr/bin/env python3
"""
文字起こし・要約処理のファクトリークラス
統一されたインターフェースで各実装を生成
"""

import os
from typing import Optional, Dict, Any
from pathlib import Path

from .base_processor import BaseTranscriber, BaseSummarizer
from .transcribe import WhisperTranscriber
from .gemini_transcribe import GeminiTranscriber
from .openai_summarize import OpenAISummarizer
from .gemini_summarize import GeminiSummarizer
from .ollama_summarize import OllamaSummarizer


class ProcessorFactory:
    """処理クラスのファクトリー"""
    
    @staticmethod
    def create_transcriber(
        model_type: str,
        **kwargs
    ) -> BaseTranscriber:
        """
        文字起こしクラスを生成
        
        Args:
            model_type: モデルタイプ（whisper, whisper-api, gemini-*）
            **kwargs: 実装固有のパラメータ
            
        Returns:
            文字起こしクラスのインスタンス
        """
        if model_type.startswith("gemini-"):
            # Geminiモデル
            return GeminiTranscriber(
                model_name=model_type,
                enable_speaker_diarization=kwargs.get('enable_speaker_diarization', True),
                api_key=kwargs.get('api_key')
            )
        elif model_type == "whisper-api":
            # Whisper API
            api_key = kwargs.get('api_key') or os.getenv("OPENAI_API_KEY")
            return WhisperTranscriber(
                use_api=True,
                api_key=api_key,
                enable_speaker_diarization=kwargs.get('enable_speaker_diarization', False),
                hf_token=kwargs.get('hf_token') or os.getenv('HF_TOKEN')
            )
        else:
            # ローカルWhisper
            return WhisperTranscriber(
                model_name=kwargs.get('model_name', 'large-v3'),
                device=kwargs.get('device', 'cuda'),
                use_api=False,
                enable_speaker_diarization=kwargs.get('enable_speaker_diarization', False),
                hf_token=kwargs.get('hf_token') or os.getenv('HF_TOKEN')
            )
            
    @staticmethod
    def create_summarizer(
        model_type: str,
        **kwargs
    ) -> BaseSummarizer:
        """
        要約クラスを生成
        
        Args:
            model_type: モデルタイプ（gpt-*, gemini-*, ollama形式）
            **kwargs: 実装固有のパラメータ
            
        Returns:
            要約クラスのインスタンス
        """
        if model_type.startswith("gemini-"):
            # Geminiモデル
            return GeminiSummarizer(
                model_name=model_type,
                api_key=kwargs.get('api_key')
            )
        elif model_type.startswith("gpt-"):
            # OpenAIモデル
            return OpenAISummarizer(
                model=model_type,
                api_key=kwargs.get('api_key')
            )
        elif ":" in model_type:
            # Ollamaモデル（model:tag形式）
            return OllamaSummarizer(model=model_type)
        else:
            # デフォルトはOpenAI
            return OpenAISummarizer(
                model="gpt-4o-mini",
                api_key=kwargs.get('api_key')
            )
            
    @staticmethod
    def is_gemini_model(model_name: str) -> bool:
        """Geminiモデルかどうかを判定"""
        return model_name.startswith("gemini-")
        
    @staticmethod
    def is_ollama_model(model_name: str) -> bool:
        """Ollamaモデルかどうかを判定"""
        return ":" in model_name and not model_name.startswith("gemini-") and not model_name.startswith("gpt-")
        
    @staticmethod
    def is_openai_model(model_name: str) -> bool:
        """OpenAIモデルかどうかを判定"""
        return model_name.startswith("gpt-") or model_name == "whisper-api"