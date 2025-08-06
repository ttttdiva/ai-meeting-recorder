#!/usr/bin/env python3
"""
会議議事録自動生成システムのメインプログラム
録音、文字起こし、要約を統合して実行
"""

import os
import sys
import subprocess
import re
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

from src.record import AudioRecorder
from src.processor_factory import ProcessorFactory
from src.remote_processor import RemoteProcessor
from src.fallback_processor import FallbackTranscriber, FallbackSummarizer


class MeetingMinutesSystem:
    """会議議事録システムのメインクラス"""
    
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
        
        # 出力ディレクトリを作成
        self.output_dir = Path("outputs")
        self.output_dir.mkdir(exist_ok=True)
        
        # FFmpegのパスを設定（Windows用）
        self.ffmpeg_path = self._find_ffmpeg()
        
        # 処理モードを設定
        self.processing_mode = self.config.get("processing_mode", "local")
        
        # リモート処理クライアントを初期化
        self.remote_processor = None
        self.remote_transcript_path = None  # リモート文字起こしファイルのパスを保存
        if self.processing_mode == "remote":
            try:
                self.remote_processor = RemoteProcessor()
                print(f"リモート処理モード: {self.processing_mode}")
            except Exception as e:
                print(f"リモート処理の初期化に失敗: {e}")
                print("ローカル処理モードに切り替えます")
                self.processing_mode = "local"
                
        # 文字起こし・要約クライアントを初期化
        self.transcriber = None
        self.summarizer = None
        self._setup_processors()
        
    def _setup_processors(self):
        """文字起こし・要約プロセッサーを設定"""
        # フォールバック機能が有効かチェック
        enable_fallback = self.config.get("enable_fallback", False)
        local_fallback = self.config.get("local_fallback", {})
        remote_fallback = self.config.get("remote_fallback", {})
        
        # 文字起こしプロセッサー
        record_model = self.config.get("record_model", "whisper")
        enable_diarization = self.config.get("enable_speaker_diarization", 
                                            record_model.startswith("gemini-"))
        
        if enable_fallback:
            # フォールバック機能付き文字起こしプロセッサー
            primary_config = {
                "model": record_model,
                "enable_speaker_diarization": enable_diarization,
                "model_name": self.config.get("whisper_model", "large-v3"),
                "hf_token": os.getenv('HF_TOKEN')
            }
            
            # ローカルフォールバック設定を取得
            local_transcribe_fallbacks = []
            if "transcribe" in local_fallback:
                local_transcribe_fallbacks = local_fallback["transcribe"].get("fallback_models", [])
            
            # リモートフォールバック設定を取得
            ssh_hosts = remote_fallback.get("ssh_hosts", []) if remote_fallback.get("enabled", False) else []
            remote_transcribe_models = []
            if "transcribe" in remote_fallback:
                remote_transcribe_models = remote_fallback["transcribe"].get("fallback_models", [])
            
            self.transcriber = FallbackTranscriber(
                primary_config=primary_config,
                fallback_configs=local_transcribe_fallbacks,
                ssh_fallback_hosts=ssh_hosts,
                remote_fallback_models=remote_transcribe_models
            )
            print(f"文字起こしモデル: {record_model} (フォールバック有効)")
            if local_transcribe_fallbacks:
                print(f"  ローカルフォールバック: {len(local_transcribe_fallbacks)}個")
            if ssh_hosts:
                print(f"  リモートフォールバック: {len(ssh_hosts)}個のホスト")
        else:
            # 従来の文字起こしプロセッサー
            try:
                self.transcriber = ProcessorFactory.create_transcriber(
                    record_model,
                    enable_speaker_diarization=enable_diarization,
                    model_name=self.config.get("whisper_model", "large-v3"),
                    hf_token=os.getenv('HF_TOKEN')
                )
                print(f"文字起こしモデル: {record_model}")
                if enable_diarization:
                    print("話者識別機能: 有効")
            except Exception as e:
                print(f"文字起こしプロセッサーの初期化に失敗: {e}")
                self.transcriber = None
                    
        # 要約プロセッサー
        llm_model = self.config.get("llm_model", "gpt-4o-mini")
        
        if enable_fallback:
            # フォールバック機能付き要約プロセッサー
            primary_config = {"model": llm_model}
            
            # ローカルフォールバック設定を取得
            local_summarize_fallbacks = []
            if "summarize" in local_fallback:
                local_summarize_fallbacks = local_fallback["summarize"].get("fallback_models", [])
            
            # リモートフォールバック設定を取得
            ssh_hosts = remote_fallback.get("ssh_hosts", []) if remote_fallback.get("enabled", False) else []
            remote_summarize_models = []
            if "summarize" in remote_fallback:
                remote_summarize_models = remote_fallback["summarize"].get("fallback_models", [])
            
            self.summarizer = FallbackSummarizer(
                primary_config=primary_config,
                fallback_configs=local_summarize_fallbacks,
                ssh_fallback_hosts=ssh_hosts,
                remote_fallback_models=remote_summarize_models
            )
            print(f"要約モデル: {llm_model} (フォールバック有効)")
            if local_summarize_fallbacks:
                print(f"  ローカルフォールバック: {len(local_summarize_fallbacks)}個")
            if ssh_hosts:
                print(f"  リモートフォールバック: {len(ssh_hosts)}個のホスト")
        else:
            # 従来の要約プロセッサー
            try:
                self.summarizer = ProcessorFactory.create_summarizer(llm_model)
                print(f"要約モデル: {llm_model}")
            except Exception as e:
                print(f"要約プロセッサーの初期化に失敗: {e}")
                self.summarizer = None
        
    def _load_config(self, config_path: str) -> dict:
        """設定ファイルを読み込み"""
        config_path = Path(config_path)
        if not config_path.exists():
            print(f"警告: 設定ファイル {config_path} が見つかりません。デフォルト設定を使用します。")
            return {
                "llm_model": "gpt-4o",
                "record_model": "whisper",
                "device_index": 0,
                "enable_summarization": True
            }
            
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
            
    def _find_ffmpeg(self) -> Optional[str]:
        """FFmpegの実行可能ファイルを探す"""
        # よくあるFFmpegのパス
        common_paths = [
            r"C:\Program Files\FFmpeg\bin\ffmpeg.exe",
            r"C:\Program Files (x86)\FFmpeg\bin\ffmpeg.exe",
            r"C:\ffmpeg\bin\ffmpeg.exe",
            "ffmpeg"  # PATHに含まれている場合
        ]
        
        for path in common_paths:
            try:
                # パスが存在するか、実行可能かチェック
                result = subprocess.run([path, "-version"], 
                                      capture_output=True, 
                                      text=True)
                if result.returncode == 0:
                    print(f"FFmpegを検出: {path}")
                    return path
            except:
                continue
                
        print("警告: FFmpegが見つかりません。音声圧縮はスキップされます。")
        return None
        
    def compress_audio(self, input_path: Path, output_path: Path) -> bool:
        """
        音声ファイルをMP3に圧縮
        
        Args:
            input_path: 入力WAVファイル
            output_path: 出力MP3ファイル
            
        Returns:
            成功したかどうか
        """
        if not self.ffmpeg_path:
            print("FFmpegが利用できないため、圧縮をスキップします")
            return False
            
        try:
            # FFmpegコマンドを実行
            cmd = [
                self.ffmpeg_path,
                "-i", str(input_path),
                "-acodec", "libmp3lame",
                "-b:a", "24k",
                "-ar", "16000",
                "-ac", "1",
                "-q:a", "9",
                "-f", "mp3",
                "-vn",
                "-y",
                str(output_path)
            ]
            
            print("音声ファイルを圧縮中...")
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                print(f"圧縮完了: {output_path}")
                # 元のWAVファイルを削除
                input_path.unlink()
                return True
            else:
                print(f"圧縮エラー: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"圧縮中にエラーが発生: {e}")
            return False
            
    def record_meeting(self) -> Optional[Path]:
        """
        会議を録音
        
        Returns:
            録音ファイルのパス
        """
        print("=== 録音開始 ===")
        recorder = AudioRecorder(output_dir=str(self.output_dir))
        
        # 録音実行
        wav_file = recorder.start_recording()
        
        if wav_file is None:
            print("録音に失敗しました")
            return None
            
        # MP3に圧縮
        mp3_file = Path(str(wav_file).replace('.wav', '.mp3'))
        if self.compress_audio(Path(wav_file), mp3_file):
            return mp3_file
        else:
            return Path(wav_file)
            
    def transcribe_recording(self, audio_path: Path) -> Optional[Path]:
        """
        録音を文字起こし
        
        Args:
            audio_path: 音声ファイルのパス
            
        Returns:
            文字起こしファイルのパス
        """
        print("\n=== 文字起こし開始 ===")
        
        # 出力ファイル名を生成
        transcript_path = audio_path.with_suffix('.txt')
        
        # 処理モードに応じて実行方法を選択
        if self.processing_mode == "remote" and self.remote_processor:
            # リモートで文字起こし
            try:
                result = self.remote_processor.process_audio_remote(
                    audio_path, 
                    model_name=self.config.get("whisper_model", "large-v3"),
                    language=self.config.get("language", "ja"),
                    enable_speaker_diarization=self.config.get("enable_speaker_diarization", False)
                )
                
                if result:
                    print(f"\nリモート文字起こし完了")
                    # リモートファイルパスを保存
                    self.remote_transcript_path = result[1] if isinstance(result, tuple) else None
                    return result[0] if isinstance(result, tuple) else result
                else:
                    print("リモート文字起こしに失敗")
            except Exception as e:
                print(f"リモート文字起こしエラー: {e}")
                
            print("リモート文字起こしに失敗しました")
            return None
        else:
            # ローカルで文字起こし
            if self.transcriber:
                try:
                    text = self.transcriber.transcribe(
                        audio_path,
                        transcript_path,
                        language=self.config.get("language", "ja")
                    )
                    
                    if text is not None:
                        print(f"\n文字起こし完了: {len(text)} 文字")
                        self._clean_transcript_text(transcript_path)
                        return transcript_path
                    else:
                        print("文字起こしに失敗")
                        return None
                except Exception as e:
                    print(f"文字起こしエラー: {e}")
                    return None
            else:
                print("文字起こしプロセッサーが初期化されていません")
                return None
            
    def _clean_transcript_text(self, transcript_path: Path) -> None:
        """
        文字起こしテキストをクリーンアップ（無駄な空白除去と話者識別時の改行処理）
        
        Args:
            transcript_path: 文字起こしファイルのパス
        """
        # Whisper特有のハルシネーションパターン
        whisper_patterns = {
            'ご視聴', '視聴', 'チャンネル登録', '高評価', 'コメント欄',
            '次回の動画', '次の動画', '最後まで見て', '動画をご覧', 'ご覧いただき',
            'お聞きいただき', '配信', 'ライブ', '今回は以上',
            'それでは、また', 'さようなら', 'それでは、お待ちしております',
            'お会いしましょう', 'お楽しみに', '楽しみにして',
            'ありがとうございました', 'ご視聴ありがとうございました',
            'ご視聴いただきありがとうございました', 'ご視聴頂きありがとうございました',
            'see you', 'bye bye',
            'thank you for watching', 'thanks for watching',
            '[音楽]', '[拍手]', '[無音]', '[♪', '♪',
            '(音楽)', '(拍手)', 'subtitle', 'transcribe', 'amara.org'
        }
        
        try:
            with open(transcript_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 行ごとに処理
            lines = content.split('\n')
            cleaned_lines = []
            
            for line in lines:
                # 行全体の連続する半角スペースを単一スペースに変換
                line = re.sub(r' +', ' ', line)
                # 行の先頭と末尾の空白を除去
                line = line.strip()
                
                if line:  # 空行でない場合
                    # Whisperハルシネーションパターンのチェック
                    is_hallucination = False
                    lower_line = line.lower()
                    
                    # パターンマッチング
                    for pattern in whisper_patterns:
                        if pattern.lower() in lower_line:
                            # パターンが行の大部分を占める場合はハルシネーションと判定
                            if len(pattern) > len(line) * 0.5:
                                is_hallucination = True
                                print(f"ハルシネーションを除去: {line}")
                                break
                            # 短い行で特定のパターンのみの場合もハルシネーション
                            if len(line) < 20 and pattern.lower() == lower_line:
                                is_hallucination = True
                                print(f"ハルシネーションを除去: {line}")
                                break
                            # 行全体がハルシネーションパターンで構成されている場合
                            if len(line.strip()) < 50:  # 短い行の場合
                                # パターンを含む短い行をチェック
                                if any(p in pattern.lower() for p in ['チャンネル', '登録', '高評価', '視聴']):
                                    is_hallucination = True
                                    print(f"ハルシネーションを除去: {line}")
                                    break
                    
                    # 繰り返しパターンの検出
                    if not is_hallucination:
                        words = line.split()
                        if len(words) >= 3:
                            # 同じ単語が3回以上連続する場合
                            for i in range(len(words) - 2):
                                if words[i] == words[i+1] == words[i+2]:
                                    # 特定の繰り返しパターンのみをハルシネーションとする
                                    repeat_word = words[i].lower()
                                    if repeat_word in ['ありがとうございました', 'ありがとう', 'ございました']:
                                        is_hallucination = True
                                        print(f"ハルシネーションを除去（繰り返し）: {line}")
                                        break
                    
                    # ハルシネーションでない場合のみ追加
                    if not is_hallucination:
                        # 話者識別パターンをチェック（例: "Speaker 1:", "話者A:", "[発言者1]"など）
                        speaker_pattern = r'^(Speaker\s*\d+|話者[A-Za-z0-9]+|発言者\d+|\[.*?\])\s*[:：]'
                        if re.match(speaker_pattern, line):
                            # 話者識別がある場合は前に空行を追加（最初の行でない場合）
                            if cleaned_lines:
                                cleaned_lines.append('')
                        cleaned_lines.append(line)
            
            # クリーンアップされたテキストを書き戻し
            cleaned_content = '\n'.join(cleaned_lines)
            with open(transcript_path, 'w', encoding='utf-8') as f:
                f.write(cleaned_content)
                
            print(f"文字起こしテキストをクリーンアップしました")
            
        except Exception as e:
            print(f"テキストクリーンアップエラー: {e}")

    def summarize_transcript(self, transcript_path: Path) -> Optional[Path]:
        """
        文字起こしを要約
        
        Args:
            transcript_path: 文字起こしファイルのパス
            
        Returns:
            要約ファイルのパス
        """
        print("\n=== 要約開始 ===")
        
        # 出力ファイル名を生成
        summary_path = transcript_path.with_stem(transcript_path.stem + "_summary")
        
        # temp_context.mdファイルのパス
        context_file = Path("temp_context.md")
        
        try:
            # コンテキストを読み込む
            context = None
            if context_file.exists():
                with open(context_file, 'r', encoding='utf-8') as f:
                    context_content = f.read()
                    if context_content and context_content != "# 会議の追加情報":
                        context = context_content
            
            # 処理モードに応じて実行方法を選択
            if self.processing_mode == "remote" and self.remote_processor:
                # リモートで要約を実行
                return self._summarize_remote(transcript_path, summary_path, context)
            else:
                # ローカルで要約を実行
                return self._summarize_local(transcript_path, summary_path, context)
                
        finally:
            # 要約完了後、temp_context.mdを空にする
            if context_file.exists():
                with open(context_file, 'w', encoding='utf-8') as f:
                    f.write("# 会議の追加情報")
                print("\ntemp_context.mdの内容をクリアしました")
            
    def _summarize_remote(self, transcript_path: Path, summary_path: Path, context: Optional[str]) -> Optional[Path]:
        """リモートで要約を実行"""
        llm_model = self.config.get("llm_model", "gpt-4o-mini")
        
        try:
            # リモートで要約
            try:
                # リモート文字起こしファイルパスを使用
                remote_transcript_path = getattr(self, 'remote_transcript_path', None)
                
                # コンテキストファイルを一時保存
                context_file = None
                if context:
                    context_file = Path("temp_context.md")
                    with open(context_file, 'w', encoding='utf-8') as f:
                        f.write(context)
                
                result = self.remote_processor.process_summarization_remote(
                    transcript_path, 
                    summary_path, 
                    llm_model,
                    context_file,
                    remote_transcript_path=remote_transcript_path
                )
                
                if result:
                    print(f"\nリモート要約完了")
                    return result
                else:
                    print("リモート要約に失敗")
            except Exception as e:
                print(f"リモート要約エラー: {e}")
            finally:
                # 接続は維持（process_audio_file内で最終的に切断される）
                pass
                
            # フォールバック: ローカル処理
            print("ローカル処理にフォールバック")
            return self._summarize_local(transcript_path, summary_path, context)
        except Exception as e:
            print(f"要約処理エラー: {e}")
            return None
    
    def _summarize_local(self, transcript_path: Path, summary_path: Path, context: Optional[str]) -> Optional[Path]:
        """ローカルで要約を実行"""
        if self.summarizer:
            try:
                success = self.summarizer.summarize(
                    transcript_path,
                    summary_path,
                    context=context
                )
                
                if success:
                    print(f"\n要約完了")
                    return summary_path
                else:
                    print("要約に失敗")
                    return None
            except Exception as e:
                print(f"要約エラー: {e}")
                return None
        else:
            print("要約プロセッサーが初期化されていません")
            return None
            
    def process_audio_file(self, audio_path: Path):
        """
        既存の音声ファイルを処理
        
        Args:
            audio_path: 音声ファイルのパス
        """
        print(f"音声ファイルを処理: {audio_path}")
        print(f"処理モード: {self.processing_mode}")
        
        try:
            # 通常の処理フロー（リモートモードでも文字起こし→要約の順で実行）
            # 文字起こし
            transcript_path = self.transcribe_recording(audio_path)
            if transcript_path is None:
                print("文字起こしに失敗しました")
                return
                
            # 要約
            enable_summarization = self.config.get("enable_summarization", True)
            if enable_summarization:
                summary_path = self.summarize_transcript(transcript_path)
                if summary_path is None:
                    print("要約に失敗しました")
                    return
                    
                print(f"\n処理完了！")
                print(f"文字起こし: {transcript_path}")
                print(f"要約: {summary_path}")
            else:
                print(f"\n処理完了！")
                print(f"文字起こし: {transcript_path}")
                print(f"要約: スキップ（設定により無効）")
        finally:
            # リモート処理の場合、SSH接続を切断
            if self.processing_mode == "remote" and self.remote_processor and self.remote_processor.ssh_client:
                self.remote_processor.disconnect()
        
    def run_full_pipeline(self):
        """録音から要約までの全工程を実行"""
        # 録音
        audio_path = self.record_meeting()
        if audio_path is None:
            print("録音に失敗しました")
            return
            
        # 処理
        self.process_audio_file(audio_path)


def main():
    """メイン関数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="会議議事録自動生成システム"
    )
    parser.add_argument(
        "audio_file",
        nargs="?",
        help="処理する音声ファイル（省略した場合は録音から開始）"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="設定ファイルのパス"
    )
    
    args = parser.parse_args()
    
    try:
        # システムを初期化
        system = MeetingMinutesSystem(config_path=args.config)
        
        if args.audio_file:
            # 既存の音声ファイルを処理
            audio_path = Path(args.audio_file)
            if not audio_path.exists():
                print(f"エラー: ファイルが見つかりません: {audio_path}")
                sys.exit(1)
            system.process_audio_file(audio_path)
        else:
            # 録音から実行
            system.run_full_pipeline()
            
    except KeyboardInterrupt:
        print("\n処理を中断しました")
        sys.exit(0)
    except Exception as e:
        print(f"エラー: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()