"""
後方互換性のための関数
既存のコードからの移行を容易にするため
"""

from pathlib import Path
from typing import Optional, Union

from .processor_factory import ProcessorFactory


def transcribe_audio(
    audio_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    use_api: bool = False,
    api_key: Optional[str] = None,
    model_name: str = "large-v3",
    device: str = "cuda",
    language: str = "ja"
) -> str:
    """
    音声ファイルを文字起こしする便利関数（後方互換性）
    
    Args:
        audio_path: 音声ファイルのパス
        output_path: 出力テキストファイルのパス（任意）
        use_api: APIを使用するかどうか
        api_key: OpenAI APIキー（API使用時）
        model_name: Whisperモデル名（ローカル使用時）
        device: 実行デバイス（ローカル使用時）
        language: 言語コード
        
    Returns:
        文字起こしテキスト
    """
    audio_path = Path(audio_path)
    
    # デフォルト出力パス
    if output_path is None:
        output_path = audio_path.with_suffix(".txt")
    else:
        output_path = Path(output_path)
    
    # 文字起こしクラスを作成
    if use_api:
        transcriber = ProcessorFactory.create_transcriber("whisper-api", api_key=api_key)
    else:
        transcriber = ProcessorFactory.create_transcriber(
            "whisper",
            model_name=model_name,
            device=device
        )
    
    # 文字起こし実行
    text = transcriber.transcribe(audio_path, output_path, language=language)
    
    if text is None:
        raise RuntimeError("文字起こしに失敗しました")
        
    return text


def summarize_transcript(
    transcript_path: Path,
    output_path: Path,
    api_key: str,
    model: str = "gpt-4o-mini",
    context_file: Optional[Path] = None
) -> None:
    """
    文字起こしテキストを要約（後方互換性）
    
    Args:
        transcript_path: 文字起こしファイルのパス
        output_path: 要約を保存するパス
        api_key: OpenAI APIキー
        model: 使用するモデル
        context_file: 追加コンテキストファイルのパス（オプション）
    """
    # コンテキストを読み込み
    context = None
    if context_file and context_file.exists():
        with open(context_file, 'r', encoding='utf-8') as f:
            context = f.read().strip()
    
    # 要約クラスを作成
    summarizer = ProcessorFactory.create_summarizer(model, api_key=api_key)
    
    # 要約実行
    success = summarizer.summarize(transcript_path, output_path, context=context)
    
    if not success:
        raise RuntimeError("要約に失敗しました")