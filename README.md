# 会議議事録自動生成システム

音声を自動で録音・文字起こし・要約して議事録を作成するAIシステムです。

## 🎯 主な機能

- **🎤 自動録音**: マイク + システム音声を同時録音
- **📝 高精度文字起こし**: OpenAI Whisper による日本語対応
- **📋 AI要約**: GPT-4o/Gemini/Ollama で議事録形式に要約
- **👥 話者識別**: 発言者を自動で区別（オプション）
- **🔄 柔軟な処理**: ローカル/API/リモートサーバー対応

## ⚡ 処理フロー

```
🎤 録音 → 📝 文字起こし → 📋 AI要約 → 💾 議事録生成
   ↓           ↓            ↓
システム音声   Whisper      GPT-4o等
 + マイク    (local/API)   (複数LLM対応)
```

### 詳細フロー
1. **録音**: マイク・システム音声 → WAV合成 → MP3圧縮
2. **文字起こし**: Whisper(ローカル/API) → テキスト化 + 話者識別
3. **要約**: LLM → Markdown形式の議事録生成

## 🚀 セットアップ

### 簡単セットアップ（Windows）
1. `setup.bat` を実行 → 自動でインストール完了！

### 手動セットアップ
```bash
git clone [repository-url]
cd ai-meeting-recorder
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### 必要な設定
1. **OpenAI APIキー**: `.env`ファイルに`OPENAI_API_KEY=your_key`
2. **FFmpeg**: setup.batで自動インストール（手動の場合は[公式サイト](https://ffmpeg.org/)から）

## 📖 使用方法

```bash
# 基本使用（録音→文字起こし→要約）
python main.py

# 既存音声ファイルを処理
python main.py audio_file.mp3
```

### 使用シナリオ
- **社内会議・オンライン会議** → Zoom/Teams対応
- **セミナー・講演** → 長時間音声の要約
- **インタビュー** → 取材内容の整理

### 出力ファイル
`outputs/` フォルダに以下が生成：
- `recording_YYYYMMDD_HHMMSS.mp3` （音声）
- `recording_YYYYMMDD_HHMMSS.txt` （文字起こし）
- `recording_YYYYMMDD_HHMMSS_summary.txt` （議事録）

---

## 🔧 システム要件・詳細設定

<details>
<summary>システム要件（クリックして展開）</summary>

### 必須
- Python 3.8+、OpenAI APIキー、FFmpeg
- Windows推奨（Linux/macOSでも動作）

### 推奨スペック
- 16GB RAM、NVIDIA GPU（8GB VRAM）、10GB空き容量

</details>

<details>
<summary>話者識別機能（オプション）</summary>

```bash
pip install pyannote.audio==3.3.2
```
HuggingFace トークンを`.env`に`HF_TOKEN=your_token`で設定

</details>

<details>
<summary>高度な設定・トラブルシューティング</summary>

### config.yaml設定例
```yaml
llm_model: "gpt-4o"
record_model: "whisper"  # または "whisper-api"
enable_speaker_diarization: true
```

### よくある問題
- **録音できない** → 音声デバイス設定を確認
- **GPUメモリ不足** → `export CUDA_VISIBLE_DEVICES=""`でCPU強制
- **FFmpegエラー** → setup.batを再実行

### API料金目安
- Whisper API: $0.006/分、GPT-4o: $0.01-0.03/1Kトークン

</details>