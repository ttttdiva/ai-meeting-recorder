#!/usr/bin/env python3
"""
Ollamaを使用した文字起こし要約モジュール（リファクタリング版）
"""

import os
import subprocess
from pathlib import Path
from typing import Optional

try:
    from .base_processor import BaseSummarizer
except ImportError:
    # スクリプトとして直接実行される場合
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.base_processor import BaseSummarizer


class OllamaSummarizer(BaseSummarizer):
    """Ollamaを使用した要約クラス"""
    
    def __init__(self, model: str = "qwen2.5:32b"):
        """
        初期化
        
        Args:
            model: 使用するOllamaモデル
        """
        super().__init__()
        self.model = model
        self.ollama_cmd = os.environ.get('OLLAMA_PATH', 'ollama')
        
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
            **kwargs: その他のパラメータ
            
        Returns:
            成功したかどうか
        """
        try:
            # 文字起こしテキストを読み込み
            transcript = self.load_transcript(transcript_path)
            
            # プロンプトを構築
            prompt = self._create_prompt(transcript, context)
            
            # Ollamaコマンドを実行
            cmd = [
                self.ollama_cmd, "run", self.model,
                prompt
            ]
            
            self.logger.info(f"Ollamaで要約を実行中: モデル={self.model}")
            
            # デバッグ: Ollamaの存在確認
            if os.getenv('DEBUG_MODE', '').lower() == 'true':
                try:
                    check_result = subprocess.run(
                        [self.ollama_cmd, "version"], 
                        capture_output=True, 
                        text=True,
                        stdin=subprocess.DEVNULL
                    )
                    self.logger.debug(f"Ollamaバージョン: {check_result.stdout.strip()}")
                except Exception as e:
                    self.logger.warning(f"Ollamaコマンドの実行確認に失敗: {e}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding='utf-8',
                stdin=subprocess.DEVNULL,  # SSH経由での入力待ちを防ぐ
                timeout=600  # 10分のタイムアウト
            )
            
            if result.returncode != 0:
                self.logger.error(f"Ollama実行エラー: {result.stderr}")
                return False
            
            summary = result.stdout.strip()
            
            if not summary:
                self.logger.error("Ollamaからの応答が空でした")
                return False
                
            # 要約を保存
            self.save_summary(summary, output_path)
            return True
            
        except subprocess.TimeoutExpired as e:
            self.logger.error(f"Ollama実行がタイムアウトしました (600秒): {e}")
            return False
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Ollama実行エラー: {e}")
            return False
        except Exception as e:
            self.logger.error(f"要約処理中にエラーが発生しました: {e}")
            return False
            
    def _create_prompt(self, transcript: str, context: Optional[str]) -> str:
        """要約用のプロンプトを作成"""
        template = """以下の文字起こしテキストから、要点を整理した議事録を作成してください。

【作成ルール】
- 日時・参加者がわかる場合は冒頭に記載
- 議題・アジェンダごとに整理
- 重要な決定事項は「決定事項」として明記
- 次のアクション項目は「アクション項目」として担当者と期日を含めて記載
- 箇条書きを活用して読みやすく整理
{context}

【文字起こしテキスト】
{transcript}

【議事録】
"""
        
        context_str = ""
        if context and context != "# 会議の追加情報":
            context_str = f"\n\n【追加コンテキスト】\n{context}"
            
        return template.format(context=context_str, transcript=transcript)


def main():
    """コマンドラインインターフェース"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Ollama APIを使用して文字起こしテキストを要約"
    )
    parser.add_argument(
        "transcript",
        help="文字起こしファイルのパス"
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="要約を保存するパス"
    )
    parser.add_argument(
        "-m", "--model",
        default="llama3.2:latest",
        help="使用するモデル"
    )
    parser.add_argument(
        "-c", "--context",
        help="追加コンテキストファイルのパス"
    )
    
    args = parser.parse_args()
    
    # 要約を実行
    summarizer = OllamaSummarizer(model=args.model)
    
    # コンテキストを読み込む
    context = None
    if args.context:
        context_path = Path(args.context)
        if context_path.exists():
            context = context_path.read_text(encoding="utf-8")
    
    success = summarizer.summarize(
        transcript_path=Path(args.transcript),
        output_path=Path(args.output),
        context=context
    )
    
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    import sys
    main()
