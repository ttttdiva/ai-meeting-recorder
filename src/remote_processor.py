from pathlib import Path
import os
from typing import Optional, Tuple
import paramiko
from dotenv import load_dotenv

# .envファイルを読み込む
load_dotenv()

class RemoteProcessor:
    def __init__(self):
        self.hostname = os.getenv('REMOTE_HOSTNAME')
        self.port = int(os.getenv('REMOTE_PORT', 22))
        self.username = os.getenv('REMOTE_USERNAME')
        self.key_file_path = os.getenv('REMOTE_KEY_FILE_PATH')
        # リモートディレクトリのパスの末尾の区切り文字を削除して正規化
        self.remote_dir = os.getenv('REMOTE_DIR', '').rstrip('/\\')
        self.ssh_client = None

    def _load_private_key(self):
        """
        秘密鍵をロード
        """
        try:
            return paramiko.RSAKey.from_private_key_file(self.key_file_path)
        except paramiko.ssh_exception.SSHException:
            try:
                return paramiko.Ed25519Key.from_private_key_file(self.key_file_path)
            except paramiko.ssh_exception.SSHException:
                return paramiko.RSAKey.from_private_key_file(self.key_file_path, password='')
        except FileNotFoundError:
            print(f"秘密鍵の読み込みに失敗: {self.key_file_path}")
            raise
        except Exception as e:
            print(f"秘密鍵の読み込みエラー: {e}")
            raise

    def _create_ssh_connection(self):
        """
        SSH接続を作成
        """
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            private_key = self._load_private_key()
            ssh.connect(
                hostname=self.hostname,
                port=self.port,
                username=self.username,
                pkey=private_key
            )
            print(f"SSH接続成功: {self.hostname}:{self.port}")
            return ssh
        except Exception as e:
            print(f"SSH接続失敗: {e}")
            raise

    def connect(self) -> bool:
        """
        リモートサーバーに接続
        """
        try:
            self.ssh_client = self._create_ssh_connection()
            return True
        except Exception as e:
            print(f"接続エラー: {e}")
            return False

    def disconnect(self):
        """リモートサーバーから切断"""
        if self.ssh_client:
            self.ssh_client.close()
            self.ssh_client = None
            print("SSH接続を切断しました")

    def _transfer_file_to_remote(self, local_file: Path, remote_filename: str) -> str:
        """
        ローカルファイルをリモートに転送
        SFTPはLinux形式のパス区切り文字'/'を期待するため、それを使用する
        """
        if not self.ssh_client:
            raise RuntimeError("SSH接続が確立されていません")
        
        # SFTP用に常に'/'を使用
        remote_file_path = f"{self.remote_dir}/{remote_filename}".replace('\\', '/')
        
        try:
            with self.ssh_client.open_sftp() as sftp:
                sftp.put(str(local_file), remote_file_path)
                print(f"ファイル転送完了: {local_file} -> {remote_file_path}")
                return remote_file_path
        except Exception as e:
            print(f"ファイル転送失敗: {e}")
            raise

    def _download_file_from_remote(self, remote_file: str, local_file: Path) -> bool:
        """
        リモートファイルをローカルにダウンロード
        """
        if not self.ssh_client:
            raise RuntimeError("SSH接続が確立されていません")
        
        # SFTP用に常に'/'を使用
        remote_file_sftp = str(remote_file).replace('\\', '/')

        try:
            with self.ssh_client.open_sftp() as sftp:
                sftp.get(remote_file_sftp, str(local_file))
                print(f"ファイルダウンロード完了: {remote_file_sftp} -> {local_file}")
                return True
        except Exception as e:
            print(f"ファイルダウンロード失敗: {e}")
            return False

    def _execute_remote_command(self, command: str) -> Tuple[str, str, int]:
        """
        リモートでコマンドを実行
        """
        if not self.ssh_client:
            raise RuntimeError("SSH接続が確立されていません")
        try:
            stdin, stdout, stderr = self.ssh_client.exec_command(command)
            stdout_data = stdout.read()
            stderr_data = stderr.read()
            exit_code = stdout.channel.recv_exit_status()
            
            # Windowsのコマンドプロンプトはcp932を使用
            try:
                stdout_result = stdout_data.decode('cp932', errors='replace')
                stderr_result = stderr_data.decode('cp932', errors='replace')
            except:
                stdout_result = stdout_data.decode('utf-8', errors='replace')
                stderr_result = stderr_data.decode('utf-8', errors='replace')
            
            return stdout_result, stderr_result, exit_code
        except Exception as e:
            print(f"リモートコマンド実行失敗: {e}")
            raise

    def _cleanup_remote_files(self, *remote_files: str):
        """リモートの一時ファイルを削除"""
        if not self.ssh_client:
            return
        
        for remote_file in remote_files:
            try:
                # Windows用にパスを正規化
                remote_file_win = str(remote_file).replace('/', '\\')
                command = f'del /f /q "{remote_file_win}"'
                self._execute_remote_command(command)
                print(f"リモートファイル削除: {remote_file}")
            except Exception as e:
                print(f"ファイル削除エラー ({remote_file}): {e}")

    def process_audio_remote(self, audio_file: Path, model_name: str = "base", language: str = "ja", enable_speaker_diarization: bool = False) -> Optional[Tuple[Path, str]]:
        """
        リモートサーバーで音声ファイルを文字起こし
        """
        print("=== リモート処理開始 ===")
        # 既に接続されていない場合のみ接続
        need_disconnect = False
        if not self.ssh_client:
            if not self.connect():
                raise RuntimeError("リモートサーバーへの接続に失敗しました")
            need_disconnect = True

        files_to_cleanup = []
        try:
            # 1. ファイル転送 (SFTPは'/'区切りを期待)
            remote_audio_path_sftp = self._transfer_file_to_remote(audio_file, audio_file.name)
            files_to_cleanup.append(remote_audio_path_sftp)

            # 2. リモートコマンド用のパスを準備 (Windowsは'\'区切り)
            remote_dir_win = self.remote_dir.replace('/', '\\')
            python_executable = f"{remote_dir_win}\\venv\\Scripts\\python.exe"
            remote_audio_path_win = remote_audio_path_sftp.replace('/', '\\')
            
            # 文字起こしの出力ファイル名は音声ファイルのディレクトリではなく、リモートディレクトリに保存
            transcript_filename = audio_file.stem + ".txt"
            remote_transcript_path_win = f"{remote_dir_win}\\{transcript_filename}"
            remote_transcript_path_sftp = f"{self.remote_dir}/{transcript_filename}"

            # 3. リモートコマンドを構築（venv環境をアクティベートしてから実行）
            # 音声ファイル名のみを指定し、出力パスも相対パスで指定
            audio_filename = audio_file.name
            transcribe_command = f'cd "{remote_dir_win}" && "{remote_dir_win}\\venv\\Scripts\\activate.bat" && python -W ignore -m src.transcribe "{audio_filename}" -o "{transcript_filename}" --model "{model_name}" --language "{language}"'
            
            # 話者識別オプションを追加
            if enable_speaker_diarization:
                transcribe_command += ' --speaker-diarization'
                # HF_TOKEN環境変数の設定も追加（リモート環境で必要な場合）
                hf_token = os.getenv('HF_TOKEN')
                if hf_token:
                    transcribe_command += f' --hf-token "{hf_token}"'
            
            print("リモートで文字起こし実行中...")
            print(f"実行コマンド: {transcribe_command}")
            stdout, stderr, exit_code = self._execute_remote_command(transcribe_command)
            
            if exit_code != 0:
                if stdout:
                    print(f"標準出力: {stdout}")
                if stderr:
                    print(f"標準エラー: {stderr}")

            if exit_code != 0:
                # FutureWarningは無視して実際のエラーのみを確認
                # Warningの行や関連するコード行を除外
                if stderr:
                    non_warning_lines = []
                    for line in stderr.split('\n'):
                        line = line.strip()
                        if line and not any(pattern in line for pattern in ['FutureWarning', 'torch.load', 'checkpoint =', 'weights_only=False', 'map_location=device']):
                            non_warning_lines.append(line)
                    
                    if non_warning_lines:
                        error_msg = f"文字起こしエラー: {stderr}"
                        print(error_msg)
                        raise RuntimeError(error_msg)

            files_to_cleanup.append(remote_transcript_path_sftp)
            
            # ファイルの存在を確認
            check_command = f'if exist "{remote_transcript_path_win}" (echo EXIST) else (echo NOT_EXIST)'
            check_stdout, _, _ = self._execute_remote_command(check_command)
            print(f"ファイル存在確認: {check_stdout.strip()}")

            # 4. 結果をダウンロード
            local_transcript_path = audio_file.parent / transcript_filename
            if self._download_file_from_remote(remote_transcript_path_sftp, local_transcript_path):
                print(f"リモート処理完了: {local_transcript_path}")
                # 文字起こしファイルを要約で使うため、音声ファイルのみ削除
                self._cleanup_remote_files(remote_audio_path_sftp)
                return local_transcript_path, remote_transcript_path_sftp
            else:
                error_msg = "結果ファイルのダウンロードに失敗"
                print(error_msg)
                raise RuntimeError(error_msg)
        except Exception as e:
            print(f"リモート処理エラー: {e}")
            raise
        finally:
            # 常にクリーンアップを行う
            if files_to_cleanup:
                # 要約で使うファイル以外を削除（文字起こしファイルは残す）
                self._cleanup_remote_files(*[f for f in files_to_cleanup if not f.endswith('.txt')])
            # 自分で接続した場合のみ切断
            if need_disconnect:
                self.disconnect()

    def process_summarization_remote(
        self,
        transcript_file: Path,
        output_file: Path,
        llm_model: str,
        context_file: Optional[Path] = None,
        remote_transcript_path: Optional[str] = None
    ) -> Optional[Path]:
        """
        リモートサーバーで要約を実行
        """
        print("=== リモート要約開始 ===")
        # 既に接続されていない場合のみ接続
        need_disconnect = False
        if not self.ssh_client:
            if not self.connect():
                raise RuntimeError("リモートサーバーへの接続に失敗しました")
            need_disconnect = True

        files_to_cleanup = []
        try:
            # 1. 必要なファイルをリモートに転送
            if remote_transcript_path:
                remote_transcript_path_sftp = remote_transcript_path
                print(f"既存のリモートファイルを使用: {remote_transcript_path_sftp}")
            else:
                remote_transcript_path_sftp = self._transfer_file_to_remote(transcript_file, transcript_file.name)
            files_to_cleanup.append(remote_transcript_path_sftp)

            remote_context_path_sftp = None
            if context_file and context_file.exists():
                remote_context_path_sftp = self._transfer_file_to_remote(context_file, context_file.name)
                files_to_cleanup.append(remote_context_path_sftp)

            # 2. リモートコマンド用のパスを準備 (Windowsは'\'区切り)
            remote_dir_win = self.remote_dir.replace('/', '\\')
            python_executable = f"{remote_dir_win}\\venv\\Scripts\\python.exe"
            remote_transcript_path_win = remote_transcript_path_sftp.replace('/', '\\')

            summary_filename = transcript_file.stem + "_summary.txt"
            remote_summary_path_win = f"{remote_dir_win}\\{summary_filename}"
            remote_summary_path_sftp = f"{self.remote_dir}/{summary_filename}"
            
            context_arg = ""
            if remote_context_path_sftp:
                remote_context_path_win = remote_context_path_sftp.replace('/', '\\')
                context_arg = f' -c "{remote_context_path_win}"'

            # 3. 実行するスクリプトを選択（相対パスで指定）
            summarize_script = ""
            if ":" in llm_model and not llm_model.startswith("gemini-") and not llm_model.startswith("gpt-"):
                summarize_script = "src\\ollama_summarize.py"
            elif llm_model.startswith("gemini-"):
                summarize_script = "src\\gemini_summarize.py"
            else:
                summarize_script = "src\\openai_summarize.py"

            # 4. リモートコマンドを構築（venv環境をアクティベートしてから実行）
            # PYTHONPATHを設定して相対インポートを可能にする
            transcript_name = transcript_file.name
            summary_name = summary_filename
            summarize_command = f'cd "{remote_dir_win}" && "{remote_dir_win}\\venv\\Scripts\\activate.bat" && set PYTHONPATH={remote_dir_win} && python -B "{summarize_script}" "{transcript_name}" -o "{summary_name}" -m "{llm_model}"{context_arg}'

            print(f"リモートで要約実行中 (モデル: {llm_model})...")
            stdout, stderr, exit_code = self._execute_remote_command(summarize_command)
            
            if exit_code != 0:
                if stdout:
                    print(f"要約標準出力: {stdout[:500]}...")
                if stderr:
                    print(f"要約標準エラー: {stderr[:500]}...")

            if exit_code != 0:
                error_msg = f"要約実行エラー: {stderr}\n標準出力: {stdout}"
                print(error_msg)
                raise RuntimeError(error_msg)
            
            files_to_cleanup.append(remote_summary_path_sftp)
            
            # ファイルの存在を確認
            check_command = f'if exist "{remote_summary_path_win}" (echo EXIST) else (echo NOT_EXIST)'
            check_stdout, _, _ = self._execute_remote_command(check_command)
            print(f"要約ファイル存在確認: {check_stdout.strip()}")

            # 5. 結果をダウンロード
            if self._download_file_from_remote(remote_summary_path_sftp, output_file):
                print(f"リモート要約完了: {output_file}")
                return output_file
            else:
                error_msg = "要約結果のダウンロードに失敗"
                print(error_msg)
                raise RuntimeError(error_msg)
        except Exception as e:
            print(f"リモート要約エラー: {e}")
            raise
        finally:
            if files_to_cleanup:
                self._cleanup_remote_files(*files_to_cleanup)
            # 自分で接続した場合のみ切断
            if need_disconnect:
                self.disconnect()