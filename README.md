# 📈 TradeWhisper

> *Hear the signals before they hit the chart.*

**TradeWhisper** is a high-performance, real-time audio transcription and AI trade signal extraction platform. It monitors up to 5 concurrent YouTube live streams or recorded video feeds, transcribes them using a single shared instance of `large-v3-turbo` on a local GPU, and runs advanced semantic signal analysis using Gemini Flash to extract trade setups. Alerts are pushed in real-time to a dark-mode web dashboard and a Telegram group bot.

---

## ✨ Features

* **⚡ Shared-Model GPU Efficiency**: Loads the Whisper model once on local GPU VRAM (~2.5GB flat memory footprint on RTX 4050 6GB), processing stream slots sequentially to prevent CUDA memory limits.
* **🎥 Multi-Stream Concurrent Watcher**: Connects up to 5 YouTube live streams or recorded videos simultaneously.
* **⏱️ Start Timestamp Seeking**: Allows entering an optional start time (e.g. `30:00` or `1:15:00`) for recorded videos to skip directly to relevant sections.
* **🔄 Real-time Seek Emulation**: Simulates a live feed by forcing ffmpeg to process local audio files at exactly `1.0x` playback speed, preventing process early-exits.
* **🔍 Dual-Tab AI Inspector Console**:
  * **Subtitles Tab**: Shows Devanagari and English transcripts scrolling in real-time.
  * **AI Inspector Tab**: Shows the exact prompt context sent to Gemini and the raw JSON response returned.
  * **Visual Alerts**: The inspector tab pulses yellow when new analysis logs arrive.
* **📢 Telegram Bot Alerts**: Automatically formats and posts detected signals (Asset, Buy/Sell, Entry, Take Profit, Stop Loss, and reasoning) to your Telegram chat or group.
* **🔊 Synthesized Audio Alerts**: Plays soft rising synth tones for BUY signals and double warning beeps for SELL signals using native browser Web Audio API (no external asset dependencies).
* **🛡️ Defensive Fault Tolerance**: Ignores exit status 1 signals or warnings from `yt-dlp` due to missing JS runtimes by directly verifying physical audio files on disk.

---

## 🛠️ Tech Stack

* **Backend**: Python, FastAPI, Uvicorn, `faster-whisper` (CTranslate2), `google-genai` SDK, Pydantic, Jinja2, `ffmpeg`.
* **Frontend**: HTML5, Vanilla CSS3 (Glassmorphism), JavaScript (WebSockets, Web Audio API).

---

## 📂 Project Directory Structure

```text
Trade-whisper/
│
├── templates/
│   └── index.html               # Real-time Glassmorphic Dashboard
│
├── venv/                        # Python Virtual Environment
├── requirements.txt             # Python Package Dependencies
├── multi_stream_transcriber.py  # FastAPI Server & Shared-Model Pipeline
├── live_transcriber.py          # Original Single-Stream Pipeline
└── README.md                    # Project Documentation
```

---

## ⚙️ Installation & Setup

### Prerequisites
1. **NVIDIA GPU**: Required for local CUDA GPU execution.
2. **CUDA Toolkit & cuDNN**: Installed and matching your GPU drivers.
3. **FFmpeg**: Must be installed and registered on your system's PATH.

### 1. Clone the Project & Setup Virtual Environment
```bash
git clone https://github.com/sohan565/Trade-whisper.git
cd Trade-whisper
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Package Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Environment Variables
You must set your API keys and group IDs in your terminal session before launching the server:

```powershell
# 1. Google AI Studio API Key (Required for Trade Detection)
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"

# 2. Telegram Bot Credentials (Optional, set to enable telegram notifications)
$env:TELEGRAM_BOT_TOKEN="YOUR_TELEGRAM_BOT_TOKEN"
$env:TELEGRAM_CHAT_ID="YOUR_TELEGRAM_CHAT_ID"
```

---

## 🚀 Running the Platform

1. **Activate the environment and start the server**:
   ```powershell
   .\venv\Scripts\Activate.ps1
   python -u multi_stream_transcriber.py
   ```
2. **Access the Dashboard**:
   Open your browser and navigate to:
   👉 **`http://localhost:8000`**

3. **Connect a Stream**:
   * Paste any YouTube Live stream or recorded video link.
   * (Optional) Enter a start time for recorded streams (e.g. `10:00` or `1:30:00`).
   * Click **Connect Stream** and watch subtitles and AI trade alerts stream in!

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
