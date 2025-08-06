"""
会議議事録自動生成システムのコアモジュール
"""

from .record import AudioRecorder
from .remote_processor import RemoteProcessor

# 統一インターフェース
from .base_processor import BaseTranscriber, BaseSummarizer
from .processor_factory import ProcessorFactory

# 文字起こしモジュール
from .transcribe import WhisperTranscriber
from .gemini_transcribe import GeminiTranscriber

# 要約モジュール
from .openai_summarize import OpenAISummarizer
from .gemini_summarize import GeminiSummarizer
from .ollama_summarize import OllamaSummarizer

# 後方互換性（古いAPIのための関数）
from .compat import transcribe_audio, summarize_transcript

__all__ = [
    'AudioRecorder',
    'RemoteProcessor',
    # 統一インターフェース
    'BaseTranscriber',
    'BaseSummarizer',
    'ProcessorFactory',
    # 文字起こし
    'WhisperTranscriber',
    'GeminiTranscriber',
    # 要約
    'OpenAISummarizer',
    'GeminiSummarizer',
    'OllamaSummarizer',
    # 後方互換性
    'transcribe_audio',
    'summarize_transcript'
]

__version__ = '2.0.0'