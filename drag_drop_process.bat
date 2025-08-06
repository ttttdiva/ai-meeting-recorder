@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM FFmpegをPATHに追加（必要に応じて）
SET PATH=C:\ffmpeg\bin;%PATH%

REM スクリプトのディレクトリに移動
cd /d "%~dp0"

REM 引数チェック
if "%~1"=="" (
    echo.
    echo エラー: MP3ファイルをドラッグ＆ドロップしてください
    echo.
    pause
    exit /b 1
)

REM venv環境をアクティベート
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo.
    echo エラー: venv環境のアクティベートに失敗しました
    echo.
    pause
    exit /b 1
)

REM Python スクリプトを実行（引数を引用符で囲んで渡す）
echo.
echo === 処理開始 ===
:loop
if "%~1"=="" goto endloop
echo ファイル: "%~1"
python drag_drop_process.py "%~1"
if errorlevel 1 (
    echo.
    echo エラー: 処理に失敗しました
    echo.
)
shift
goto loop
:endloop

echo.
echo === すべての処理が完了しました ===
echo.
pause

REM 終了
endlocal