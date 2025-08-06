#!/usr/bin/env python3
"""
音声録音モジュール
マイクとシステム音声（スピーカー）を同時に録音し、単一のファイルに合成する
"""

import os
import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import soundcard as sc
import sounddevice as sd
import soundfile as sf
from pydub import AudioSegment


class AudioRecorder:
    """音声録音を管理するクラス"""
    
    def __init__(self, output_dir="recordings"):
        """
        初期化
        
        Args:
            output_dir: 録音ファイルの保存ディレクトリ
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 録音設定
        self.is_recording = True
        self.captured_frames_speaker = []
        self.captured_frames_mic = []
        
        # サンプリングレート設定（48kHzに統一）
        self.samplerate_speaker = 48000
        self.samplerate_mic = 48000
        
        # 録音設定の最適化
        self.blocksize = 8192  # 約170ms@48kHz
        self.numframes = 4096  # 約85ms@48kHz（blocksizeより小さく設定）
        
        # 一時ファイル名
        self.temp_speaker_file = self.output_dir / "temp_speaker.wav"
        self.temp_mic_file = self.output_dir / "temp_mic.wav"
        
        # デバイス設定
        try:
            self.default_speaker = sc.default_speaker()
            self.speaker_mic = sc.get_microphone(
                id=str(self.default_speaker.name), 
                include_loopback=True
            )
        except Exception as e:
            print(f"スピーカーデバイスの取得に失敗しました: {e}")
            self.speaker_mic = None
            
    def capture_speaker_audio(self):
        """スピーカー音声を録音"""
        if self.speaker_mic is None:
            print("スピーカー録音をスキップします")
            return
            
        try:
            with self.speaker_mic.recorder(
                samplerate=self.samplerate_speaker,
                blocksize=self.blocksize
            ) as recorder:
                print("スピーカー録音を開始しました...")
                while self.is_recording:
                    frames = recorder.record(numframes=self.numframes)
                    self.captured_frames_speaker.append(frames)
                    
            # データを結合して保存
            audio_data = np.concatenate(self.captured_frames_speaker, axis=0)
            sf.write(
                file=str(self.temp_speaker_file),
                data=audio_data[:, 0],
                samplerate=self.samplerate_speaker
            )
            print("スピーカー録音が完了しました")
            
        except Exception as e:
            print(f"スピーカー録音中にエラーが発生しました: {e}")
            
    def capture_mic_audio(self):
        """マイク音声を録音"""
        recording_buffer = []
        
        def callback(indata, frames, time, status):
            if status:
                print(f"録音ステータス: {status}")
            recording_buffer.append(indata.copy())
            
        try:
            with sd.InputStream(
                samplerate=self.samplerate_mic,
                channels=1,
                blocksize=self.blocksize,
                callback=callback
            ):
                print("マイク録音を開始しました...")
                while self.is_recording:
                    sd.sleep(85)  # 約85ms間隔でnumframesに合わせる
                    
            # データを結合して保存
            audio_data = np.concatenate(recording_buffer, axis=0)
            sf.write(
                file=str(self.temp_mic_file),
                data=audio_data,
                samplerate=self.samplerate_mic
            )
            print("マイク録音が完了しました")
            
        except Exception as e:
            print(f"マイク録音中にエラーが発生しました: {e}")
            
    def combine_audio_files(self, output_filename=None):
        """
        録音した音声ファイルを合成
        
        Args:
            output_filename: 出力ファイル名（指定しない場合は自動生成）
            
        Returns:
            合成後のファイルパス
        """
        if output_filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"recording_{timestamp}.wav"
            
        output_path = self.output_dir / output_filename
        
        try:
            # 両方のファイルが存在する場合は合成
            if self.temp_speaker_file.exists() and self.temp_mic_file.exists():
                speaker_audio = AudioSegment.from_file(str(self.temp_speaker_file))
                mic_audio = AudioSegment.from_file(str(self.temp_mic_file))
                
                # 音声を合成（マイクをメインに、スピーカーを重ねる）
                combined = mic_audio.overlay(speaker_audio, position=0)
                combined.export(str(output_path), format="wav")
                
                # 一時ファイルを削除
                self.temp_speaker_file.unlink()
                self.temp_mic_file.unlink()
                
            # マイクのみの場合
            elif self.temp_mic_file.exists():
                self.temp_mic_file.rename(output_path)
                
            # スピーカーのみの場合
            elif self.temp_speaker_file.exists():
                self.temp_speaker_file.rename(output_path)
                
            else:
                print("録音ファイルが見つかりません")
                return None
                
            print(f"録音ファイルを保存しました: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"ファイル合成中にエラーが発生しました: {e}")
            return None
            
    def start_recording(self):
        """録音を開始"""
        # 録音スレッドを作成
        threads = []
        
        # スピーカー録音スレッド
        if self.speaker_mic is not None:
            speaker_thread = threading.Thread(target=self.capture_speaker_audio)
            speaker_thread.start()
            threads.append(speaker_thread)
            
        # マイク録音スレッド
        mic_thread = threading.Thread(target=self.capture_mic_audio)
        mic_thread.start()
        threads.append(mic_thread)
        
        # ユーザー入力待ち
        print("\n録音中... Enterキーを押すと停止します")
        input()
        
        # 録音を停止
        self.is_recording = False
        
        # スレッドの終了を待つ
        for thread in threads:
            thread.join()
            
        # ファイルを合成
        return self.combine_audio_files()


def main():
    """メイン関数（テスト用）"""
    recorder = AudioRecorder()
    output_file = recorder.start_recording()
    
    if output_file:
        print(f"\n録音完了: {output_file}")
    else:
        print("\n録音に失敗しました")
        

if __name__ == "__main__":
    main()