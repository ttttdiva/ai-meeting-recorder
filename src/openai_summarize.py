#!/usr/bin/env python3
"""
OpenAI APIを使用した文字起こし要約モジュール（リファクタリング版）
"""

import os
from pathlib import Path
from typing import Optional, List

from openai import OpenAI

try:
    from .base_processor import BaseSummarizer
except ImportError:
    # スクリプトとして直接実行される場合
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.base_processor import BaseSummarizer


class OpenAISummarizer(BaseSummarizer):
    """OpenAI APIを使用した要約クラス"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """
        初期化
        
        Args:
            api_key: OpenAI APIキー（Noneの場合は環境変数から取得）
            model: 使用するモデル
        """
        super().__init__()
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEYが設定されていません")
            
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        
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
            
            # テキストをチャンクに分割
            chunks = self._chunk_text(transcript)
            
            if len(chunks) == 1:
                # 単一チャンクの場合
                summary = self._summarize_single_chunk(transcript, context)
            else:
                # 複数チャンクの場合
                summary = self._summarize_multiple_chunks(chunks, context)
                
            # 要約を保存
            self.save_summary(summary, output_path)
            return True
            
        except Exception as e:
            self.logger.error(f"要約エラー: {e}")
            return False
            
    def _chunk_text(self, text: str, max_length: int = 8000) -> List[str]:
        """
        長いテキストをチャンクに分割
        
        Args:
            text: 分割するテキスト
            max_length: 各チャンクの最大文字数
            
        Returns:
            チャンクのリスト
        """
        if len(text) <= max_length:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # チャンクの終了位置を決定
            end = start + max_length
            
            # 文の区切りを探す（。！？のいずれか）
            if end < len(text):
                # 区切り文字を後ろから探す
                for i in range(end, start + max_length // 2, -1):
                    if text[i] in '。！？':
                        end = i + 1
                        break
            
            chunks.append(text[start:end])
            start = end
        
        return chunks
        
    def _summarize_single_chunk(self, transcript: str, context: Optional[str]) -> str:
        """単一チャンクの要約を生成"""
        system_prompt = self.format_prompt(self.SUMMARY_PROMPT_TEMPLATE, context)
        user_prompt = f"以下の文字起こしテキストから議事録を作成してください：\n\n{transcript}"
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=4000
        )
        
        return response.choices[0].message.content
        
    def _summarize_multiple_chunks(self, chunks: List[str], context: Optional[str]) -> str:
        """複数チャンクの要約を生成"""
        self.logger.info(f"テキストを{len(chunks)}個のチャンクに分割して処理します...")
        
        # 各チャンクを要約
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            self.logger.info(f"チャンク {i+1}/{len(chunks)} を処理中...")
            
            system_prompt = self.format_prompt(self.CHUNK_PROMPT_TEMPLATE, context)
            user_prompt = f"以下のテキストから重要なポイントを箇条書きで抽出してください：\n\n{chunk}"
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=2000
            )
            
            chunk_summaries.append(response.choices[0].message.content)
        
        # チャンクの要約を統合
        self.logger.info("要約を統合中...")
        
        combined_summary = "\n\n".join([
            f"【パート{i+1}】\n{summary}" 
            for i, summary in enumerate(chunk_summaries)
        ])
        
        system_prompt = self.format_prompt(self.SUMMARY_PROMPT_TEMPLATE, context)
        user_prompt = f"以下の要約を統合して、構造化された議事録を作成してください：\n\n{combined_summary}"
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=4000
        )
        
        return response.choices[0].message.content


def main():
    """コマンドラインインターフェース"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="OpenAI APIを使用して文字起こしテキストを要約"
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
        default="gpt-4o-mini",
        help="使用するモデル"
    )
    parser.add_argument(
        "-c", "--context",
        help="追加コンテキストファイルのパス"
    )
    
    args = parser.parse_args()
    
    # 要約を実行
    summarizer = OpenAISummarizer(model=args.model)
    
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
