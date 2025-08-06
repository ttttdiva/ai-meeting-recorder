#!/usr/bin/env python3
"""
音声文字起こしモジュール（リファクタリング版）
Whisperを使用して音声ファイルをテキストに変換する
"""

import os
import sys
import re
from pathlib import Path
from typing import Optional, Set, Dict, Any, List, Tuple

import whisper
from openai import OpenAI
import numpy as np

# Pyannote.audio用インポート（オプション）
try:
    from pyannote.audio import Pipeline
    import torch
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False

# 相対インポートの代わりに、スクリプトとして実行される場合の対処
try:
    from .base_processor import BaseTranscriber
except ImportError:
    # スクリプトとして直接実行される場合
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from base_processor import BaseTranscriber


class WhisperTranscriber(BaseTranscriber):
    """Whisperを使用した音声文字起こしクラス"""
    
    # Whisper特有のハルシネーションパターン
    WHISPER_HALLUCINATION_PATTERNS: Set[str] = {
        'ご視聴', '視聴', 'チャンネル登録', '高評価', 'コメント欄',
        '次回の動画', '次の動画', '最後まで見て', '動画をご覧', 'ご覧いただき',
        'お聞きいただき', '配信', 'ライブ', '今回は以上',
        'それでは、また', 'さようなら', 'それでは、お待ちしております',
        'お会いしましょう', 'お楽しみに', '楽しみにして',
        'ありがとうございました', 'ご視聴ありがとうございました',
        'ご視聴いただきありがとうございました', 'ご視聴頂きありがとうございました',
        'よろしくお願いします', 'よろしくお願いいたします', 'お願いします',
        'はい', 'ありがとうございます', 'ありがとう',
        'see you', 'bye bye',
        'thank you for watching', 'thanks for watching',
        '[音楽]', '[拍手]', '[無音]', '[♪', '♪',
        '(音楽)', '(拍手)', 'subtitle', 'transcribe', 'amara.org'
    }
    
    def __init__(
        self, 
        model_name: str = "large-v3",
        device: str = "cuda",
        use_api: bool = False,
        api_key: Optional[str] = None,
        enable_speaker_diarization: bool = False,
        hf_token: Optional[str] = None
    ):
        """
        初期化
        
        Args:
            model_name: Whisperモデル名（ローカル用）
            device: 実行デバイス（cuda/cpu）
            use_api: APIを使用するかどうか
            api_key: OpenAI APIキー（API使用時）
            enable_speaker_diarization: 話者識別を有効にするかどうか
            hf_token: HuggingFace認証トークン（話者識別使用時）
        """
        super().__init__()
        self.model_name = model_name
        self.device = device
        self.use_api = use_api
        self.model = None
        self.api_client = None
        self.enable_speaker_diarization = enable_speaker_diarization
        self.hf_token = hf_token
        self.diarization_pipeline = None
        
        if use_api:
            if not api_key:
                raise ValueError("API使用時はAPIキーが必要です")
            self.api_client = OpenAI(api_key=api_key)
            
        # 話者識別機能の初期化チェック
        if enable_speaker_diarization:
            if not PYANNOTE_AVAILABLE:
                raise ValueError("話者識別機能を使用するにはpyannote.audioが必要です: pip install pyannote.audio")
            if not hf_token and not os.getenv('HF_TOKEN'):
                self.logger.info("HF_TOKENが設定されていません。ローカルキャッシュからモデルを読み込みます。")
        
    def _load_local_model(self):
        """ローカルWhisperモデルを読み込み"""
        if self.model is None:
            self.logger.info(f"Whisperモデル '{self.model_name}' を読み込み中...")
            try:
                import torch
                
                # CUDA詳細情報を表示（デバッグモード時のみ）
                if os.getenv('DEBUG_MODE', '').lower() == 'true':
                    self.logger.debug(f"PyTorchバージョン: {torch.__version__}")
                    self.logger.debug(f"CUDA利用可能: {torch.cuda.is_available()}")
                    if torch.cuda.is_available():
                        self.logger.debug(f"CUDA バージョン: {torch.version.cuda}")
                        self.logger.debug(f"GPU数: {torch.cuda.device_count()}")
                        for i in range(torch.cuda.device_count()):
                            self.logger.debug(f"GPU {i}: {torch.cuda.get_device_name(i)}")
                
                # CUDAが利用可能か確認
                if self.device == "cuda" and not torch.cuda.is_available():
                    self.logger.warning("CUDAが利用できません。CPUモードに切り替えます。")
                    self.device = "cpu"
                    
                self.model = whisper.load_model(self.model_name, device=self.device)
                self.logger.info(f"モデルを読み込みました（デバイス: {self.device}）")
            except Exception as e:
                self.logger.error(f"モデルの読み込みに失敗しました: {e}")
                raise
                
    def _load_diarization_pipeline(self):
        """話者識別パイプラインを読み込み"""
        if not self.enable_speaker_diarization:
            return
            
        if self.diarization_pipeline is None:
            self.logger.info("話者識別パイプラインを読み込み中...")
            try:
                # HuggingFace認証トークンを取得
                auth_token = self.hf_token or os.getenv('HF_TOKEN')
                
                # 話者識別パイプラインを初期化（ローカルキャッシュ優先）
                try:
                    # まずローカルキャッシュから読み込み試行
                    self.diarization_pipeline = Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-3.1",
                        use_auth_token=False,  # ローカルキャッシュ使用時は認証不要
                        local_files_only=True  # ローカルファイルのみ使用
                    )
                    self.logger.info("ローカルキャッシュからモデルを読み込みました")
                except Exception:
                    # ローカルキャッシュが無い場合のみオンラインから読み込み
                    if auth_token:
                        self.diarization_pipeline = Pipeline.from_pretrained(
                            "pyannote/speaker-diarization-3.1",
                            use_auth_token=auth_token
                        )
                        self.logger.info("オンラインからモデルを読み込みました")
                    else:
                        raise Exception("ローカルキャッシュが見つからず、HF_TOKENも設定されていません")
                
                # デバイス設定
                device = torch.device('cuda' if self.device == 'cuda' and torch.cuda.is_available() else 'cpu')
                self.diarization_pipeline.to(device)
                
                self.logger.info(f"話者識別パイプラインを読み込みました（デバイス: {device}）")
            except Exception as e:
                self.logger.error(f"話者識別パイプラインの読み込みに失敗しました: {e}")
                self.logger.warning("話者識別機能を無効化します")
                self.enable_speaker_diarization = False
                raise
                
    def transcribe(
        self, 
        audio_path: Path, 
        output_path: Path,
        language: str = "ja",
        initial_prompt: Optional[str] = None,
        **kwargs
    ) -> Optional[str]:
        """
        音声ファイルを文字起こし
        
        Args:
            audio_path: 音声ファイルのパス
            output_path: 出力テキストファイルのパス
            language: 言語コード
            initial_prompt: 初期プロンプト（ローカル用）
            **kwargs: その他のパラメータ
            
        Returns:
            文字起こしテキスト（失敗時はNone）
        """
        if not audio_path.exists():
            self.logger.error(f"音声ファイルが見つかりません: {audio_path}")
            return None
            
        try:
            # 話者識別が有効な場合は、先に話者識別を実行
            diarization_result = None
            if self.enable_speaker_diarization:
                self._load_diarization_pipeline()
                diarization_result = self._perform_speaker_diarization(audio_path)
            
            if self.use_api:
                text = self._transcribe_api(audio_path, language, initial_prompt)
                segments = None  # APIではセグメント情報が取得できない
            else:
                text, segments = self._transcribe_local_with_segments(audio_path, language, initial_prompt)
                
            if text is not None:
                # 話者識別結果がある場合は統合
                if diarization_result and self.enable_speaker_diarization:
                    if segments:
                        # セグメント情報がある場合は正確なマッピング
                        text = self._integrate_speaker_labels_with_segments(segments, diarization_result)
                    else:
                        # セグメント情報がない場合は従来の方法
                        text = self._integrate_speaker_labels(text, diarization_result)
                    
                self.save_transcription(text, output_path)
                return text
            else:
                return None
                
        except Exception as e:
            self.logger.error(f"文字起こしエラー: {e}")
            return None
            
    def _transcribe_local(
        self,
        audio_path: Path,
        language: str,
        initial_prompt: Optional[str]
    ) -> Optional[str]:
        """ローカルWhisperモデルで文字起こし（テキストのみ）"""
        text, _ = self._transcribe_local_with_segments(audio_path, language, initial_prompt)
        return text
        
    def _transcribe_local_with_segments(
        self,
        audio_path: Path,
        language: str,
        initial_prompt: Optional[str]
    ) -> Tuple[Optional[str], Optional[List[Dict[str, Any]]]]:
        """ローカルWhisperモデルで文字起こし（セグメント情報付き）"""
        self._load_local_model()
        
        self.logger.info(f"文字起こしを開始: {audio_path}")
        
        try:
            # Whisperで文字起こし
            result = self.model.transcribe(
                str(audio_path),
                language=language,
                initial_prompt=initial_prompt,
                verbose=False
            )
            
            text = result["text"].strip()
            segments = result.get("segments", [])
            
            # ハルシネーションのフィルタリング
            text = self._filter_hallucinations(text, segments)
            
            self.logger.info("文字起こしが完了しました")
            return text, segments
            
        except Exception as e:
            self.logger.error(f"ローカル文字起こし中にエラーが発生しました: {e}")
            return None, None
            
    def _transcribe_api(
        self,
        audio_path: Path,
        language: str,
        prompt: Optional[str]
    ) -> Optional[str]:
        """Whisper APIで文字起こし"""
        if self.api_client is None:
            self.logger.error("APIクライアントが設定されていません")
            return None
            
        self.logger.info(f"API経由で文字起こしを開始: {audio_path}")
        
        try:
            with open(audio_path, "rb") as audio_file:
                # APIリクエスト
                kwargs = {
                    "model": "whisper-1",
                    "file": audio_file,
                    "language": language
                }
                if prompt:
                    kwargs["prompt"] = prompt
                    
                response = self.api_client.audio.transcriptions.create(**kwargs)
                
            text = response.text.strip()
            self.logger.info("文字起こしが完了しました")
            return text
            
        except Exception as e:
            self.logger.error(f"API文字起こし中にエラーが発生しました: {e}")
            return None
    
    def _filter_hallucinations(self, text: str, segments: list) -> str:
        """
        Whisperのハルシネーションをフィルタリング
        
        Args:
            text: 文字起こしされたテキスト
            segments: Whisperのセグメント情報（ローカルモデルのみ）
            
        Returns:
            フィルタリング後のテキスト
        """
        lines = text.split('\n')
        filtered_lines = []
        
        for line in lines:
            # 空行はそのまま保持
            if not line.strip():
                filtered_lines.append(line)
                continue
                
            # ハルシネーションパターンを含む行をチェック
            is_hallucination = False
            lower_line = line.lower()
            
            # 完全一致するハルシネーションパターンをチェック
            for pattern in self.WHISPER_HALLUCINATION_PATTERNS:
                if pattern.lower() in lower_line:
                    # パターンが行の大部分を占める場合はハルシネーションと判定
                    if len(pattern) > len(line) * 0.5:
                        is_hallucination = True
                        break
                    # 短い行で特定のパターンのみの場合もハルシネーション
                    if len(line.strip()) < 20 and pattern.lower() == lower_line.strip():
                        is_hallucination = True
                        break
            
            # 繰り返しパターンの検出
            if not is_hallucination:
                # 同じ単語やフレーズが3回以上繰り返される場合
                words = line.split()
                if len(words) >= 3:
                    # 同じ単語が3回以上連続する場合
                    for i in range(len(words) - 2):
                        # 句読点を除去して比較
                        word1 = words[i].strip('、。,.!?')
                        word2 = words[i+1].strip('、。,.!?')
                        word3 = words[i+2].strip('、。,.!?')
                        
                        if word1 == word2 == word3:
                            # 特定の繰り返しパターンのみをハルシネーションとする
                            repeat_word = word1.lower()
                            if repeat_word in ['ありがとうございました', 'ありがとう', 'ございました', 
                                             'よろしくお願いします', 'お願いします', 'はい',
                                             'thank', 'you', 'thanks', 'bye', 'goodbye']:
                                is_hallucination = True
                                break
                    
                    # 特定のフレーズの繰り返しチェック
                    if not is_hallucination and len(words) >= 6:
                        for i in range(0, len(words) - 5, 2):
                            if i + 5 < len(words):
                                phrase1 = ' '.join(words[i:i+2])
                                phrase2 = ' '.join(words[i+2:i+4])
                                phrase3 = ' '.join(words[i+4:i+6])
                                if phrase1 == phrase2 == phrase3:
                                    is_hallucination = True
                                    break
            
            if not is_hallucination:
                filtered_lines.append(line)
            else:
                self.logger.debug(f"ハルシネーションを除去: {line}")
        
        # セグメント情報がある場合は、無音部分の処理も行う
        if segments:
            filtered_text = self._filter_silence_segments(filtered_lines, segments)
        else:
            filtered_text = '\n'.join(filtered_lines)
        
        return filtered_text
    
    def _filter_silence_segments(self, lines: list, segments: list) -> str:
        """
        無音セグメントに関連するハルシネーションを除去
        
        Args:
            lines: テキスト行のリスト
            segments: Whisperのセグメント情報
            
        Returns:
            フィルタリング後のテキスト
        """
        # セグメントごとの無音判定（音声の確率が低い場合）
        filtered_segments = []
        
        for segment in segments:
            # no_speech_probが高い（0.5以上）場合は無音の可能性が高い
            if segment.get('no_speech_prob', 0) > 0.5:
                # このセグメントのテキストがハルシネーションパターンを含む場合は除外
                segment_text = segment.get('text', '').strip()
                if any(pattern in segment_text.lower() for pattern in self.WHISPER_HALLUCINATION_PATTERNS):
                    self.logger.debug(f"無音セグメントのハルシネーションを除去: {segment_text}")
                    continue
            
            if segment.get('text', '').strip():
                filtered_segments.append(segment.get('text', ''))
        
        return '\n'.join(filtered_segments) if filtered_segments else '\n'.join(lines)
    
    def _perform_speaker_diarization(self, audio_path: Path) -> Optional[List[Tuple[float, float, str]]]:
        """
        話者識別を実行
        
        Args:
            audio_path: 音声ファイルのパス
            
        Returns:
            話者識別結果のリスト（開始時間、終了時間、話者ラベル）
        """
        if not self.enable_speaker_diarization or not self.diarization_pipeline:
            return None
            
        try:
            self.logger.info(f"話者識別を実行中: {audio_path}")
            
            # 話者識別実行
            diarization = self.diarization_pipeline(str(audio_path))
            
            # 結果を処理
            speaker_segments = []
            for segment, _, speaker in diarization.itertracks(yield_label=True):
                speaker_segments.append((segment.start, segment.end, speaker))
                
            self.logger.info(f"話者識別完了: {len(speaker_segments)} セグメント検出")
            
            return speaker_segments
            
        except Exception as e:
            self.logger.error(f"話者識別エラー: {e}")
            return None
    
    def _integrate_speaker_labels(self, transcript: str, diarization_result: List[Tuple[float, float, str]]) -> str:
        """
        転写テキストに話者ラベルを統合
        
        Args:
            transcript: Whisperによる転写テキスト
            diarization_result: 話者識別結果
            
        Returns:
            話者ラベル付きテキスト
        """
        if not diarization_result:
            return transcript
            
        try:
            # 話者名を連続したアルファベットに変換
            speaker_mapping = {}
            next_speaker = ord('A')
            
            # 話者ラベルを統一
            for start_time, end_time, speaker in diarization_result:
                if speaker not in speaker_mapping:
                    speaker_mapping[speaker] = f"話者{chr(next_speaker)}"
                    next_speaker += 1
            
            # Whisperの結果がセグメント情報を含む場合の処理
            # 単純なテキストの場合は時間ベースで分割
            lines = transcript.strip().split('\n')
            
            # 話者識別結果をタイムスタンプ順にソート
            sorted_diarization = sorted(diarization_result, key=lambda x: x[0])
            
            # 簡単な話者ラベル付与（テキストを均等に分割）
            result_lines = []
            current_speaker = None
            
            for i, (start_time, end_time, speaker) in enumerate(sorted_diarization):
                mapped_speaker = speaker_mapping[speaker]
                
                # テキストの対応する部分を推定（簡単な実装）
                if i < len(lines):
                    line = lines[i].strip()
                    if line:
                        if current_speaker != mapped_speaker:
                            result_lines.append(f"{mapped_speaker}: {line}")
                            current_speaker = mapped_speaker
                        else:
                            result_lines.append(line)
                            
            # 残りの行を処理
            for i in range(len(sorted_diarization), len(lines)):
                line = lines[i].strip()
                if line:
                    if current_speaker:
                        result_lines.append(line)
                    else:
                        result_lines.append(f"話者A: {line}")
                        current_speaker = "話者A"
            
            return '\n'.join(result_lines)
            
        except Exception as e:
            self.logger.error(f"話者ラベル統合エラー: {e}")
            return transcript
    
    def _integrate_speaker_labels_with_segments(
        self, 
        segments: List[Dict[str, Any]], 
        diarization_result: List[Tuple[float, float, str]]
    ) -> str:
        """
        Whisperのセグメント情報を使用して話者ラベルを正確に統合
        
        Args:
            segments: Whisperのセグメント情報リスト
            diarization_result: 話者識別結果
            
        Returns:
            話者ラベル付きテキスト
        """
        if not segments or not diarization_result:
            return '\n'.join([seg.get('text', '').strip() for seg in segments])
            
        try:
            # 話者名マッピング作成
            speaker_mapping = {}
            next_speaker = ord('A')
            
            for _, _, speaker in diarization_result:
                if speaker not in speaker_mapping:
                    speaker_mapping[speaker] = f"話者{chr(next_speaker)}"
                    next_speaker += 1
            
            # 各セグメントに話者を割り当て
            result_lines = []
            current_speaker = None
            
            for segment in segments:
                segment_text = segment.get('text', '').strip()
                if not segment_text:
                    continue
                    
                # セグメントの中間時刻を計算
                segment_start = segment.get('start', 0)
                segment_end = segment.get('end', 0)
                segment_mid = (segment_start + segment_end) / 2
                
                # 対応する話者を見つける
                assigned_speaker = None
                for start_time, end_time, speaker in diarization_result:
                    if start_time <= segment_mid <= end_time:
                        assigned_speaker = speaker_mapping[speaker]
                        break
                
                # 話者が見つからない場合は最も近い話者を割り当て
                if not assigned_speaker:
                    min_distance = float('inf')
                    for start_time, end_time, speaker in diarization_result:
                        # セグメントの中心点から話者区間までの距離を計算
                        if segment_mid < start_time:
                            distance = start_time - segment_mid
                        elif segment_mid > end_time:
                            distance = segment_mid - end_time
                        else:
                            distance = 0
                        
                        if distance < min_distance:
                            min_distance = distance
                            assigned_speaker = speaker_mapping[speaker]
                
                # 話者ラベルを付与
                if assigned_speaker:
                    if current_speaker != assigned_speaker:
                        # 話者が変わった場合は改行してラベルを追加
                        if result_lines:
                            result_lines.append("")  # 空行を追加
                        result_lines.append(f"{assigned_speaker}: {segment_text}")
                        current_speaker = assigned_speaker
                    else:
                        # 同じ話者の場合は継続
                        result_lines.append(segment_text)
                else:
                    # 話者が不明な場合
                    result_lines.append(segment_text)
            
            return '\n'.join(result_lines)
            
        except Exception as e:
            self.logger.error(f"セグメントベース話者ラベル統合エラー: {e}")
            # エラー時はセグメントテキストをそのまま返す
            return '\n'.join([seg.get('text', '').strip() for seg in segments if seg.get('text', '').strip()])


def main():
    """コマンドラインから実行するためのメイン関数"""
    import argparse
    import logging
    
    parser = argparse.ArgumentParser(description='Whisperを使用した音声文字起こし')
    parser.add_argument('audio_file', help='音声ファイルのパス')
    parser.add_argument('-o', '--output', help='出力ファイルのパス', required=True)
    parser.add_argument('--model', default='base', help='Whisperモデル名')
    parser.add_argument('--language', default='ja', help='言語コード')
    parser.add_argument('--device', default='cuda', help='デバイス (cuda/cpu)')
    parser.add_argument('--use-api', action='store_true', help='Whisper APIを使用')
    parser.add_argument('--api-key', help='OpenAI APIキー')
    parser.add_argument('--prompt', help='初期プロンプト')
    parser.add_argument('--speaker-diarization', action='store_true', help='話者識別を有効化')
    parser.add_argument('--hf-token', help='HuggingFace認証トークン（話者識別用）')
    parser.add_argument('--debug', action='store_true', help='デバッグモード')
    
    args = parser.parse_args()
    
    # デバッグモードの設定
    if args.debug:
        os.environ['DEBUG_MODE'] = 'true'
        logging.basicConfig(level=logging.DEBUG)
    
    # 文字起こし実行
    transcriber = WhisperTranscriber(
        model_name=args.model,
        device=args.device,
        use_api=args.use_api,
        api_key=args.api_key,
        enable_speaker_diarization=args.speaker_diarization,
        hf_token=args.hf_token
    )
    
    result = transcriber.transcribe(
        audio_path=Path(args.audio_file),
        output_path=Path(args.output),
        language=args.language,
        initial_prompt=args.prompt
    )
    
    # transcribeメソッドがNoneを返した場合のみエラー
    # 空文字や短い文字列でも成功として扱う
    if result is not None:
        if len(result.strip()) == 0:
            print(f"文字起こし完了（ハルシネーション除去により空文字）: {args.output}")
        else:
            print(f"文字起こし完了: {args.output}")
        sys.exit(0)
    else:
        print("文字起こしに失敗しました")
        sys.exit(1)


if __name__ == '__main__':
    main()