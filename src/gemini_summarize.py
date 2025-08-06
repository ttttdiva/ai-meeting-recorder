#!/usr/bin/env python3
"""
Google Gemini APIを使用した文字起こし要約モジュール（リファクタリング版）
"""

import os
from pathlib import Path
from typing import Optional

import google.generativeai as genai

try:
    from .base_processor import BaseSummarizer
except ImportError:
    # スクリプトとして直接実行される場合
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.base_processor import BaseSummarizer


class GeminiSummarizer(BaseSummarizer):
    """Google Gemini APIを使用した要約クラス"""
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash"
    ):
        """
        初期化
        
        Args:
            api_key: Gemini APIキー（Noneの場合は環境変数から取得）
            model_name: 使用するGeminiモデルの名前
        """
        super().__init__()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEYが設定されていません")
        
        # Gemini APIを設定
        genai.configure(api_key=self.api_key)
        
        # モデルを初期化
        self.model_name = model_name
        self.model = genai.GenerativeModel(self.model_name)
        
        self.logger.info(f"GeminiSummarizer initialized with model: {self.model_name}")
        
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
            
            self.logger.info(f"Generating summary with Gemini {self.model_name}...")
            
            # Gemini APIで要約を生成
            response = self.model.generate_content(prompt)
            
            if not response.text:
                self.logger.error("Gemini APIからの応答が空でした")
                return False
                
            # 要約を保存
            self.save_summary(response.text, output_path)
            return True
            
        except Exception as e:
            self.logger.error(f"要約エラー: {e}")
            return False
            
    def _create_prompt(self, transcript: str, context: Optional[str]) -> str:
        """要約用のプロンプトを作成"""
        # 基本テンプレートをカスタマイズ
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
        description="Gemini APIを使用して文字起こしテキストを要約"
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
        default="gemini-2.5-flash",
        help="使用するモデル"
    )
    parser.add_argument(
        "-c", "--context",
        help="追加コンテキストファイルのパス"
    )
    
    args = parser.parse_args()
    
    # 要約を実行
    summarizer = GeminiSummarizer(model=args.model)
    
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
