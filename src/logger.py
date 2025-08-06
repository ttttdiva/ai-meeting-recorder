#!/usr/bin/env python3
"""
ログ管理ユーティリティ
環境変数とログレベルに基づいてログ出力を制御
"""

import os
import logging
from typing import Optional

# デフォルトログレベルの設定
DEFAULT_LOG_LEVEL = "INFO"

# 環境変数からログレベルを取得
LOG_LEVEL = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).upper()
DEBUG_MODE = os.getenv("DEBUG_MODE", "").lower() == "true"

# ログレベルマッピング
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL
}

# ログフォーマット設定
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DEBUG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s"


def get_logger(name: str) -> logging.Logger:
    """
    ロガーインスタンスを取得
    
    Args:
        name: ロガー名（通常は__name__を使用）
        
    Returns:
        設定済みのロガーインスタンス
    """
    logger = logging.getLogger(name)
    
    # 既にハンドラが設定されている場合はスキップ
    if logger.hasHandlers():
        return logger
    
    # ログレベルを設定
    level = LOG_LEVELS.get(LOG_LEVEL, logging.INFO)
    logger.setLevel(level)
    
    # コンソールハンドラを追加
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    
    # フォーマッタを設定（デバッグモード時は詳細）
    if DEBUG_MODE:
        formatter = logging.Formatter(DEBUG_FORMAT)
    else:
        formatter = logging.Formatter(LOG_FORMAT)
    
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger


def debug_print(message: str, logger: Optional[logging.Logger] = None):
    """
    デバッグモード時のみ出力する簡易関数
    
    Args:
        message: 出力メッセージ
        logger: 使用するロガー（省略時は標準出力）
    """
    if DEBUG_MODE:
        if logger:
            logger.debug(message)
        else:
            print(f"[DEBUG] {message}")


def info_print(message: str, logger: Optional[logging.Logger] = None):
    """
    情報レベルのメッセージを出力
    
    Args:
        message: 出力メッセージ
        logger: 使用するロガー（省略時は標準出力）
    """
    if logger:
        logger.info(message)
    else:
        print(message)


# 使用例
if __name__ == "__main__":
    # ロガーの取得例
    logger = get_logger(__name__)
    
    # 各レベルのログ出力例
    logger.debug("デバッグメッセージ（DEBUG_MODE=trueの時のみ表示）")
    logger.info("情報メッセージ")
    logger.warning("警告メッセージ")
    logger.error("エラーメッセージ")
    
    # 簡易関数の使用例
    debug_print("デバッグ専用メッセージ")
    info_print("一般情報メッセージ")