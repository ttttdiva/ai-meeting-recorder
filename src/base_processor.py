#!/usr/bin/env python3
"""
音声処理・要約処理の基底クラス
統一されたインターフェースを提供
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Dict, Any
import logging


class BaseTranscriber(ABC):
    """文字起こし処理の抽象基底クラス"""
    
    def __init__(self, **kwargs):
        """
        初期化
        
        Args:
            **kwargs: 実装固有のパラメータ
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        
    @abstractmethod
    def transcribe(
        self, 
        audio_path: Path, 
        output_path: Path,
        language: str = "ja",
        **kwargs
    ) -> Optional[str]:
        """
        音声ファイルを文字起こし
        
        Args:
            audio_path: 音声ファイルのパス
            output_path: 出力テキストファイルのパス
            language: 言語コード
            **kwargs: 実装固有のパラメータ
            
        Returns:
            文字起こしテキスト（失敗時はNone）
        """
        pass
        
    def save_transcription(
        self,
        text: str,
        output_path: Path,
        encoding: str = "utf-8"
    ) -> None:
        """
        文字起こしテキストをファイルに保存（共通実装）
        
        Args:
            text: 保存するテキスト
            output_path: 出力ファイルパス
            encoding: エンコーディング
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding=encoding) as f:
            f.write(text)
            
        self.logger.info(f"テキストを保存しました: {output_path}")


class BaseSummarizer(ABC):
    """要約処理の抽象基底クラス"""
    
    # 共通のプロンプトテンプレート
    SUMMARY_PROMPT_TEMPLATE = """あなたは会議の議事録を作成する専門家です。
文字起こしされたテキストから、構造化された議事録を作成してください。

以下の形式で出力してください：
- 日時・参加者（わかる場合）
- 議題・アジェンダ
- 議論内容（要点を箇条書きで）
- 決定事項
- アクション項目（担当者と期日を含む）
- その他の重要事項
{context}"""
    
    CHUNK_PROMPT_TEMPLATE = """あなたは会議の議事録を作成する専門家です。
文字起こしされたテキストの一部から、重要なポイントを抽出してください。
{context}"""
    
    def __init__(self, **kwargs):
        """
        初期化
        
        Args:
            **kwargs: 実装固有のパラメータ
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        
    @abstractmethod
    def summarize(
        self,
        transcript_path: Path,
        output_path: Path,
        context: Optional[str] = None,
        **kwargs
    ) -> bool:
        """
        文字起こしテキストを要約
        
        Args:
            transcript_path: 文字起こしファイルのパス
            output_path: 要約を保存するパス
            context: 追加コンテキスト
            **kwargs: 実装固有のパラメータ
            
        Returns:
            成功したかどうか
        """
        pass
        
    def load_transcript(self, transcript_path: Path) -> str:
        """
        文字起こしテキストを読み込み（共通実装）
        
        Args:
            transcript_path: 文字起こしファイルのパス
            
        Returns:
            テキスト内容
        """
        with open(transcript_path, 'r', encoding='utf-8') as f:
            return f.read()
            
    def save_summary(self, summary: str, output_path: Path) -> None:
        """
        要約を保存（共通実装）
        
        Args:
            summary: 要約テキスト
            output_path: 出力ファイルパス
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(summary)
            
        self.logger.info(f"要約を保存しました: {output_path}")
        
    def format_prompt(self, template: str, context: Optional[str] = None) -> str:
        """
        プロンプトテンプレートをフォーマット（共通実装）
        
        Args:
            template: プロンプトテンプレート
            context: 追加コンテキスト
            
        Returns:
            フォーマット済みプロンプト
        """
        context_str = ""
        if context and context != "# 会議の追加情報":
            context_str = f"\n\n【追加コンテキスト】\n{context}"
            
        return template.format(context=context_str)