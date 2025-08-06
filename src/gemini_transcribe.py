#!/usr/bin/env python3
"""
Google Gemini APIを使用した音声文字起こしモジュール（リファクタリング版）
"""

import os
import time
from pathlib import Path
from typing import Optional

import google.generativeai as genai

from .base_processor import BaseTranscriber


class GeminiTranscriber(BaseTranscriber):
    """Google Gemini APIを使用した文字起こしクラス"""
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
        enable_speaker_diarization: bool = False
    ):
        """
        初期化
        
        Args:
            api_key: Gemini APIキー（Noneの場合は環境変数GEMINI_API_KEYから取得）
            model_name: 使用するGeminiモデル名
            enable_speaker_diarization: 話者識別を有効にするかどうか
        """
        super().__init__()
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("GEMINI_API_KEYが設定されていません")
            
        # Gemini APIを設定
        genai.configure(api_key=self.api_key)
        self.model_name = model_name
        self.enable_speaker_diarization = enable_speaker_diarization
        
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
            language: 言語コード（日本語を想定）
            **kwargs: その他のパラメータ
            
        Returns:
            文字起こしテキスト（失敗時はNone）
        """
        if not audio_path.exists():
            self.logger.error(f"音声ファイルが見つかりません: {audio_path}")
            return None
            
        try:
            self.logger.info(f"Gemini APIで文字起こし中: {audio_path}")
            
            # 音声ファイルをアップロード
            self.logger.info("音声ファイルをアップロード中...")
            file_ref = genai.upload_file(str(audio_path))
            
            # 文字起こしプロンプトを作成
            if self.enable_speaker_diarization:
                # Speaker Diarizationを使用
                prompt = """この日本語音声を文字起こしして、話者を識別してください。

要件：
• 各話者を '話者A:', '話者B:' などとラベル付け
• 話者が変わるたびに改行
• フィラー ('えー', 'あー', 'えーと', 'あのー') を削除
• 適切な日本語の句読点（。、）を使用

形式：
話者A: こんにちは。今日の会議を始めます。
話者B: よろしくお願いします。
話者A: まず最初の議題について説明します。

文字起こしのみを出力してください。"""
            else:
                prompt = """Transcribe this Japanese audio with the following requirements:
1. Remove filler words like 'えー', 'あー', 'えーと', 'あのー'.
2. Use proper Japanese punctuation (。、) and avoid unnecessary spaces.
3. Format as natural Japanese text with appropriate line breaks.

Provide ONLY the transcript without any additional commentary."""
            
            # 文字起こしを実行（低温度設定で安定した出力を確保）
            self.logger.info("文字起こし実行中...")
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(
                [prompt, file_ref],
                generation_config=genai.GenerationConfig(
                    temperature=0.2,  # 低温度で安定した出力
                    top_p=0.8
                )
            )
            
            # 応答の検証
            if not response.text:
                self.logger.error("Gemini APIからの応答が空でした")
                return None
                
            text = response.text.strip()
            
            # 後処理: 不要なスペースを除去
            text = self._post_process_text(text)
            
            self.logger.info(f"Gemini文字起こし完了: {len(text)} 文字")
            
            # 結果を保存
            self.save_transcription(text, output_path)
            
            # アップロードしたファイルを削除
            try:
                genai.delete_file(file_ref.name)
                self.logger.debug("アップロードファイルを削除しました")
            except Exception as e:
                self.logger.warning(f"アップロードファイル削除警告: {e}")
                
            return text
            
        except Exception as e:
            self.logger.error(f"Gemini文字起こしエラー: {e}")
            return None
            
    def test_connection(self) -> bool:
        """
        Gemini APIの接続をテスト
        
        Returns:
            接続成功かどうか
        """
        try:
            # 簡単なテストリクエスト
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content("こんにちは")
            return response is not None and response.text is not None
        except Exception as e:
            self.logger.error(f"Gemini API接続テストエラー: {e}")
            return False
    
    def _post_process_text(self, text: str) -> str:
        """
        文字起こしテキストの後処理
        
        Args:
            text: 生のテキスト
            
        Returns:
            処理済みテキスト
        """
        # 連続する空白を1つに
        import re
        text = re.sub(r'[ \u3000]+', ' ', text)
        
        # 日本語文字の間の不要なスペースを除去
        # 漢字、ひらがな、カタカナ、日本語記号の間のスペースを除去
        # 英数字と日本語の間のスペースは保持
        text = re.sub(r'([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff])\s+([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff])', r'\1\2', text)
        
        # 助詞などの特定パターンの修正
        text = re.sub(r'(て|で|と|の|に|を|は|が|も|や|から|まで|より|ので|けど|けれど|ども|ても|でも|って|んで)\s+([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff])', r'\1\2', text)
        
        # 句読点の前後の不要なスペースを除去
        text = re.sub(r'\s+([。、！？])', r'\1', text)
        text = re.sub(r'([。！？])\s+', r'\1\n', text)  # 文末の後は改行
        text = re.sub(r'([、])\s+', r'\1', text)  # 読点の後のスペースは除去
        
        # タイムスタンプ形式の前後のスペースを整理（話者識別の場合）
        text = re.sub(r'(\d+:\d+)\s+', r'\1 ', text)
        
        # 話者ラベルの整形
        text = re.sub(r'\s*(話者[A-Z])\s*:\s*', r'\n\1: ', text)
        
        # 行頭の不要なスペースを除去
        lines = text.split('\n')
        lines = [line.strip() for line in lines if line.strip()]
        text = '\n'.join(lines)
        
        return text