#!/usr/bin/env python3
"""
MP3ファイルをドラッグ&ドロップで処理するスクリプト
文字起こしと要約を自動実行
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import shutil

import yaml
from dotenv import load_dotenv

from src.compat import transcribe_audio, summarize_transcript
from src.gemini_transcribe import GeminiTranscriber
from src.gemini_summarize import GeminiSummarizer


class DragDropProcessor:
    """ドラッグ&ドロップ処理クラス"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初期化
        
        Args:
            config_path: 設定ファイルのパス
        """
        # 環境変数を読み込み
        load_dotenv()
        
        # 設定を読み込み
        self.config = self._load_config(config_path)
        
        # OpenAI APIキーを確認
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEYが設定されていません")
            
        # 出力ディレクトリを作成
        self.output_dir = Path("outputs")
        self.output_dir.mkdir(exist_ok=True)
        
        # Gemini文字起こしクライアントを初期化
        self.gemini_transcriber = None
        record_model = self.config.get("record_model", "whisper")
        if self._is_gemini_model(record_model):
            try:
                self.gemini_transcriber = GeminiTranscriber(
                    model_name=record_model,
                    enable_speaker_diarization=True
                )
                print(f"Gemini文字起こしモード有効: {record_model}（話者識別あり）")
            except Exception as e:
                print(f"Gemini文字起こしの初期化に失敗: {e}")
                print("Whisper文字起こしにフォールバック")
                
        # Gemini要約クライアントを初期化
        self.gemini_summarizer = None
        llm_model = self.config.get("llm_model", "gpt-4o-mini")
        if self._is_gemini_model(llm_model):
            try:
                self.gemini_summarizer = GeminiSummarizer(model_name=llm_model)
                print(f"Gemini要約モード有効: {llm_model}")
            except Exception as e:
                print(f"Gemini要約の初期化に失敗: {e}")
                print("OpenAI要約にフォールバック")
    
    def _is_gemini_model(self, model_name: str) -> bool:
        """
        指定されたモデル名がGeminiモデルかどうかを判定
        
        Args:
            model_name: モデル名
            
        Returns:
            Geminiモデルかどうか
        """
        return model_name.startswith("gemini-")
        
    def _load_config(self, config_path: str) -> dict:
        """設定ファイルを読み込み"""
        config_path = Path(config_path)
        if not config_path.exists():
            print(f"警告: 設定ファイル {config_path} が見つかりません。デフォルト設定を使用します。")
            return {
                "llm_model": "gpt-4o-mini",
                "record_model": "whisper",
                "enable_summarization": True
            }
            
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
            
    def process_mp3_file(self, mp3_path: Path):
        """
        MP3ファイルを処理（文字起こし→要約）
        
        Args:
            mp3_path: MP3ファイルのパス
        """
        print(f"\n=== MP3ファイル処理開始 ===")
        print(f"ファイル: {mp3_path}")
        
        # 出力ファイル名を生成（タイムスタンプ付き）
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{timestamp}_{mp3_path.stem}"
        
        # 音声ファイルを出力ディレクトリにコピー
        output_audio_path = self.output_dir / f"{base_name}.mp3"
        shutil.copy2(mp3_path, output_audio_path)
        print(f"音声ファイルをコピー: {output_audio_path}")
        
        # 文字起こし
        transcript_path = self.output_dir / f"{base_name}_transcript.txt"
        if not self._transcribe_audio(output_audio_path, transcript_path):
            print("文字起こしに失敗しました")
            return
            
        # 要約
        enable_summarization = self.config.get("enable_summarization", True)
        if enable_summarization:
            summary_path = self.output_dir / f"{base_name}_summary.txt"
            if not self._summarize_transcript(transcript_path, summary_path):
                print("要約に失敗しました")
                return
                
            print(f"\n=== 処理完了！ ===")
            print(f"音声ファイル: {output_audio_path}")
            print(f"文字起こし: {transcript_path}")
            print(f"要約: {summary_path}")
        else:
            print(f"\n=== 処理完了！ ===")
            print(f"音声ファイル: {output_audio_path}")
            print(f"文字起こし: {transcript_path}")
            print(f"要約: スキップ（設定により無効）")
            
    def _transcribe_audio(self, audio_path: Path, transcript_path: Path) -> bool:
        """
        音声ファイルを文字起こし
        
        Args:
            audio_path: 音声ファイルのパス
            transcript_path: 出力先パス
            
        Returns:
            成功したかどうか
        """
        print("\n=== 文字起こし開始 ===")
        
        record_model = self.config.get("record_model", "whisper")
        
        # Geminiモデルが指定されている場合
        if self._is_gemini_model(record_model) and self.gemini_transcriber:
            try:
                result = self.gemini_transcriber.transcribe(audio_path, transcript_path)
                if result:
                    print(f"Gemini文字起こし完了: {record_model}（話者識別あり）")
                    return True
                else:
                    print("Gemini文字起こしに失敗、Whisperにフォールバック")
            except Exception as e:
                print(f"Gemini文字起こしエラー: {e}")
                print("Whisperにフォールバック")
        
        # Whisperで文字起こし
        try:
            use_api = record_model == "whisper-api"
            text = transcribe_audio(
                audio_path,
                transcript_path,
                use_api=use_api,
                api_key=self.api_key if use_api else None,
                model_name=self.config.get("whisper_model", "large-v3"),
                device="cuda"
            )
            
            model_type = "OpenAI Whisper API" if use_api else "ローカルWhisper"
            print(f"{model_type}文字起こし完了: {len(text)} 文字")
            return True
            
        except Exception as e:
            print(f"Whisper文字起こしエラー: {e}")
            return False
            
    def _summarize_transcript(self, transcript_path: Path, summary_path: Path) -> bool:
        """
        文字起こしを要約
        
        Args:
            transcript_path: 文字起こしファイルのパス
            summary_path: 出力先パス
            
        Returns:
            成功したかどうか
        """
        print("\n=== 要約開始 ===")
        
        llm_model = self.config.get("llm_model", "gpt-4o-mini")
        
        # temp_context.mdファイルのパス
        context_file = Path("temp_context.md")
        
        # Geminiモデルが指定されている場合
        if self._is_gemini_model(llm_model) and self.gemini_summarizer:
            try:
                result = self.gemini_summarizer.summarize_transcript(transcript_path, summary_path, context_file)
                if result:
                    print(f"Gemini要約完了: {llm_model}")
                    # temp_context.mdをクリア
                    self._clear_context_file(context_file)
                    return True
                else:
                    print("Gemini要約に失敗、OpenAIにフォールバック")
            except Exception as e:
                print(f"Gemini要約エラー: {e}")
                print("OpenAIにフォールバック")
        
        # OpenAIで要約
        try:
            # Geminiモデルが指定されている場合はデフォルトのOpenAIモデルを使用
            if self._is_gemini_model(llm_model):
                llm_model = "gpt-4o-mini"
                
            summarize_transcript(
                transcript_path,
                summary_path,
                api_key=self.api_key,
                model=llm_model,
                context_file=context_file
            )
            
            print(f"OpenAI要約完了: {llm_model}")
            # temp_context.mdをクリア
            self._clear_context_file(context_file)
            return True
            
        except Exception as e:
            print(f"OpenAI要約エラー: {e}")
            return False
    
    def _clear_context_file(self, context_file: Path):
        """temp_context.mdの内容をクリア"""
        if context_file.exists():
            with open(context_file, 'w', encoding='utf-8') as f:
                f.write("# 会議の追加情報")
            print("\ntemp_context.mdの内容をクリアしました")


def main():
    """メイン関数"""
    if len(sys.argv) < 2:
        print("使用方法: MP3ファイルをこのスクリプトにドラッグ&ドロップしてください")
        print("または: python drag_drop_process.py <MP3ファイルのパス>")
        input("\nEnterキーを押して終了...")
        sys.exit(1)
    
    try:
        # プロセッサを初期化
        processor = DragDropProcessor()
        
        # ドラッグ&ドロップされたファイルを処理
        for file_path in sys.argv[1:]:
            mp3_path = Path(file_path)
            
            # ファイルの存在確認
            if not mp3_path.exists():
                print(f"エラー: ファイルが見つかりません: {mp3_path}")
                continue
                
            # MP3ファイルか確認
            if mp3_path.suffix.lower() != '.mp3':
                print(f"エラー: MP3ファイルではありません: {mp3_path}")
                continue
                
            # 処理実行
            processor.process_mp3_file(mp3_path)
            
    except KeyboardInterrupt:
        print("\n処理を中断しました")
    except Exception as e:
        print(f"エラー: {e}")
        
    # Windows環境でウィンドウが自動的に閉じないようにする
    input("\nEnterキーを押して終了...")


if __name__ == "__main__":
    main()