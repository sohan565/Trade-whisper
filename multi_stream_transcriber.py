import os
import sys

# Load local .env variables at startup if present
if os.path.exists(".env"):
    with open(".env", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ[key.strip()] = val.strip().strip("'\"")

import site
import time
import asyncio
import subprocess
import threading
import json
import numpy as np
from typing import Dict, List, Set
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import uvicorn

# Register CUDA DLLs in site-packages for Windows before importing faster-whisper
if os.name == 'nt':
    paths_to_check = site.getsitepackages()
    if site.ENABLE_USER_SITE:
        paths_to_check.append(site.getusersitepackages())
        
    for site_dir in paths_to_check:
        nvidia_path = os.path.join(site_dir, 'nvidia')
        if os.path.exists(nvidia_path):
            for root, dirs, files in os.walk(nvidia_path):
                if 'bin' in dirs:
                    bin_dir = os.path.join(root, 'bin')
                    if any(f.endswith('.dll') for f in os.listdir(bin_dir)):
                        os.add_dll_directory(bin_dir)
                        os.environ['PATH'] = bin_dir + os.path.pathsep + os.environ['PATH']

# Force standard output and error to use UTF-8
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from faster_whisper import WhisperModel

# Check Gemini API Key
api_key = os.environ.get("GEMINI_API_KEY")
has_gemini = bool(api_key)
gemini_client = None

if has_gemini:
    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field
        gemini_client = genai.Client()
        print("Gemini API Client initialized successfully.")
        
        # Define Pydantic schema for structured trade signals
        class TradeAlert(BaseModel):
            trade_detected: bool = Field(description="True if a specific trade entry is recommended or announced, False otherwise")
            asset: str = Field(description="Name of the asset, e.g. BTC, ETH, AAPL, NIFTY")
            direction: str = Field(description="BUY or SELL")
            entry_price: str = Field(description="Entry price or price range mentioned")
            target_price: str = Field(description="Target price or take profit level, if mentioned")
            stop_loss: str = Field(description="Stop loss level, if mentioned")
            confidence: str = Field(description="HIGH, MEDIUM, or LOW")
            reasoning: str = Field(description="Brief explanation of the trade context or quotes from the speaker")
            
    except Exception as e:
        print(f"Warning: Failed to initialize Gemini SDK or Pydantic models: {e}")
        has_gemini = False
else:
    print("\n" + "="*80)
    print("WARNING: GEMINI_API_KEY environment variable is not set.")
    print("Trade detection will run in Mock Demo Mode (auto-detecting phrases like 'Buy BTC').")
    print("To enable full Gemini AI trade analysis, set the GEMINI_API_KEY environment variable.")
    print("="*80 + "\n")

# Global Shared Whisper Model
print("Loading shared faster-whisper 'large-v3-turbo' model on CUDA (float16)...")
model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
print("Whisper Model loaded successfully.")

# Slot State Definition
class SlotState:
    def __init__(self, slot_id: int):
        self.slot_id = slot_id
        self.active = False
        self.url = ""
        self.title = ""
        self.status = "Inactive"  # Inactive, Connecting, Downloading, Transcribing, Error
        
        self.audio_buffer = bytearray()
        self.buffer_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.process = None
        self.reader_thread = None
        
        self.offset_seconds = 0.0
        self.sub_index = 1
        self.temp_file = None
        self.is_live = False
        
        self.last_transcribe_time = 0.0
        self.gemini_text_buffer = []  # Subtitles accumulated since last Gemini run
        self.history_text = ""        # Rolling transcript history for context
        self.last_gemini_run_time = 0.0

# Initialize 5 Slots
slots: List[SlotState] = [SlotState(i) for i in range(5)]
slots_lock = asyncio.Lock()

# FastAPI Setup
app = FastAPI(title="Gemini Multi-Stream Trade Detector")
templates = Jinja2Templates(directory="templates")
active_connections: Set[WebSocket] = set()

# Helper Functions
def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int(round((seconds - int(seconds)) * 1000))
    if milliseconds >= 1000:
        milliseconds = 999
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"

def get_video_info(url: str):
    is_live = False
    title = "YouTube Feed"
    
    # Safe is_live check
    cmd_live = ['yt-dlp', '--no-cache-dir', '--print', '%(is_live)s', '--no-warnings', url]
    try:
        res = subprocess.run(cmd_live, capture_output=True, text=True, encoding='utf-8')
        output = res.stdout.strip().lower()
        is_live = any(x in output for x in ('true', 'yes', '1', 'live'))
    except Exception as e:
        print(f"Warning: failed to fetch is_live status for {url}: {e}")
        
    # Safe title check
    cmd_title = ['yt-dlp', '--no-cache-dir', '--print', '%(title)s', '--no-warnings', url]
    try:
        res = subprocess.run(cmd_title, capture_output=True, text=True, encoding='utf-8')
        title_out = res.stdout.strip()
        clean_lines = [line.strip() for line in title_out.split('\n') if 'warning' not in line.lower() and line.strip()]
        if clean_lines:
            title = clean_lines[-1]
    except Exception as e:
        print(f"Warning: failed to fetch title for {url}: {e}")
        
    return is_live, title

def get_direct_audio_url(url: str) -> str:
    cmd = ['yt-dlp', '--no-cache-dir', '-g', '-f', 'bestaudio', url]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = res.stdout.strip().split('\n')
        # Return the last line which contains the URL
        return out[-1]
    except Exception:
        cmd = ['yt-dlp', '--no-cache-dir', '-g', url]
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = res.stdout.strip().split('\n')
        return out[-1]

def download_audio(url: str, output_path: str) -> bool:
    cmd = ['yt-dlp', '--no-cache-dir', '-f', 'ba[ext=m4a]/ba', '-o', output_path, '--no-warnings', url]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            return True
    except Exception as e:
        print(f"Error during audio download to {output_path}: {e}")
        
    # Fallback to default format download
    cmd_fallback = ['yt-dlp', '--no-cache-dir', '-o', output_path, '--no-warnings', url]
    try:
        subprocess.run(cmd_fallback, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            return True
    except Exception:
        pass
        
    return False

def send_telegram_sync(token: str, chat_id: str, text: str):
    import urllib.request
    import urllib.parse
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown"
    }
    data = urllib.parse.urlencode(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            response.read()
            return True
    except Exception as e:
        print(f"Error sending Telegram notification with Markdown: {e}")
        # Fallback to plain text if Markdown format fails
        payload.pop("parse_mode", None)
        data = urllib.parse.urlencode(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                response.read()
                return True
        except Exception as e2:
            print(f"Error sending raw Telegram notification: {e2}")
            return False

async def send_telegram_alert(stream_title: str, asset: str, direction: str, entry_price: str, target_price: str, stop_loss: str, confidence: str, reasoning: str):
    import os
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
        
    emoji = "🟢 LONG / BUY" if direction.upper() in ("BUY", "LONG") else "🔴 SHORT / SELL"
    text = (
        f"🚨 *NEW TRADE DETECTED* 🚨\n\n"
        f"📺 *Stream*: {stream_title}\n"
        f"💰 *Asset*: **{asset}**\n"
        f"📈 *Direction*: **{emoji}**\n\n"
        f"🎯 *Entry*: `{entry_price}`\n"
        f"🚀 *Target (TP)*: `{target_price}`\n"
        f"🛡️ *Stop Loss (SL)*: `{stop_loss}`\n\n"
        f"🔥 *Confidence*: {confidence}\n"
        f"🧠 *Reasoning*: _{reasoning}_"
    )
    
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, send_telegram_sync, token, chat_id, text)

# Broadcast helper for WebSockets
async def broadcast_message(message: dict):
    if not active_connections:
        return
    dead_connections = set()
    payload = json.dumps(message)
    for conn in active_connections:
        try:
            await conn.send_text(payload)
        except Exception:
            dead_connections.add(conn)
            
    for conn in dead_connections:
        active_connections.remove(conn)

# Get current slot status payload
def get_status_payload():
    payload = {
        "type": "streams_status",
        "slots": []
    }
    for slot in slots:
        payload["slots"].append({
            "slot_id": slot.slot_id,
            "active": slot.active,
            "url": slot.url,
            "title": slot.title,
            "status": slot.status
        })
    return payload

# Audio capture thread
def capture_audio(slot: SlotState, input_source: str, start_seconds: float = 0.0, is_live: bool = False):
    # Spawn ffmpeg to decode mono PCM s16le 16000Hz
    ffmpeg_cmd = [
        'ffmpeg', '-y', '-loglevel', 'error'
    ]
    if not is_live:
        ffmpeg_cmd.append('-re')
        
    if start_seconds > 0.0:
        ffmpeg_cmd.extend(['-ss', str(start_seconds)])
        
    ffmpeg_cmd.extend([
        '-i', input_source,
        '-vn', '-ac', '1', '-ar', '16000',
        '-f', 's16le', '-c:a', 'pcm_s16le',
        'pipe:1'
    ])
    try:
        slot.process = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as e:
        print(f"Slot {slot.slot_id}: Error spawning ffmpeg: {e}")
        slot.status = "Error"
        asyncio.run(broadcast_message(get_status_payload()))
        return

    slot.status = "Transcribing"
    asyncio.run(broadcast_message(get_status_payload()))
    
    # Read output
    chunk_size = 16000 # 0.5s chunks
    while not slot.stop_event.is_set():
        try:
            data = slot.process.stdout.read(chunk_size)
            if not data:
                break
            with slot.buffer_lock:
                slot.audio_buffer.extend(data)
        except Exception:
            break

    # Read stderr to see if there was a crash
    stdout_data, stderr_data = slot.process.communicate()
    if stderr_data:
        err_msg = stderr_data.decode('utf-8', errors='ignore').strip()
        if err_msg:
            print(f"Slot {slot.slot_id}: ffmpeg exited with error:\n{err_msg}")

    # Reset slot state
    slot.active = False
    slot.status = "Inactive"
    
    # Remove temp files if any
    if slot.temp_file and os.path.exists(slot.temp_file):
        try:
            os.remove(slot.temp_file)
        except Exception:
            pass
        slot.temp_file = None
        
    asyncio.run(broadcast_message(get_status_payload()))
    print(f"Slot {slot.slot_id} stopped and cleaned up.")

# Main FastAPI routes
@app.get("/", response_class=HTMLResponse)
async def get_dashboard(request: Request):
    return templates.TemplateResponse(request, "index.html")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.add(websocket)
    try:
        # Send current slots status immediately
        await websocket.send_json(get_status_payload())
        
        while True:
            data_str = await websocket.receive_text()
            data = json.loads(data_str)
            action = data.get("action")
            
            if action == "connect":
                url = data.get("url")
                start_time = data.get("start_time", "")
                asyncio.create_task(connect_new_stream(url, start_time))
            elif action == "disconnect":
                slot_id = data.get("slot_id")
                await disconnect_slot(slot_id)
    except WebSocketDisconnect:
        active_connections.remove(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        if websocket in active_connections:
            active_connections.remove(websocket)

def parse_start_time(time_str: str) -> float:
    if not time_str or not time_str.strip():
        return 0.0
    parts = time_str.strip().split(':')
    try:
        if len(parts) == 1:
            return float(parts[0])
        elif len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        pass
    return 0.0

async def connect_new_stream(url: str, start_time: str = ""):
    start_seconds = parse_start_time(start_time)
    
    # Find free slot
    async with slots_lock:
        free_slot = None
        for s in slots:
            if not s.active:
                free_slot = s
                break
        
        if free_slot is None:
            print("Cannot connect new stream: All 5 slots are full.")
            return

        # Reserve slot
        free_slot.active = True
        free_slot.status = "Connecting"
        free_slot.url = url
        free_slot.title = "Connecting..."
        free_slot.audio_buffer.clear()
        free_slot.offset_seconds = start_seconds
        free_slot.sub_index = 1
        free_slot.stop_event.clear()
        free_slot.last_transcribe_time = time.time()
        free_slot.last_gemini_run_time = time.time()
        free_slot.gemini_text_buffer.clear()
        free_slot.history_text = ""
        
        await broadcast_message(get_status_payload())

    # Resolve URL and download (run in executor to keep loop unblocked)
    loop = asyncio.get_running_loop()
    try:
        is_live, title = await loop.run_in_executor(None, get_video_info, url)
        free_slot.title = title
        free_slot.is_live = is_live
        
        if not is_live:
            free_slot.status = "Downloading"
            await broadcast_message(get_status_payload())
            temp_file = f"temp_audio_slot_{free_slot.slot_id}_{int(time.time())}.m4a"
            success = await loop.run_in_executor(None, download_audio, url, temp_file)
            if not success:
                raise Exception("Failed to download video audio.")
            free_slot.temp_file = temp_file
            input_source = temp_file
        else:
            input_source = await loop.run_in_executor(None, get_direct_audio_url, url)
            
    except Exception as e:
        print(f"Slot {free_slot.slot_id} connection failed: {e}")
        free_slot.active = False
        free_slot.status = "Inactive"
        if free_slot.temp_file and os.path.exists(free_slot.temp_file):
            try: os.remove(free_slot.temp_file)
            except: pass
            free_slot.temp_file = None
        await broadcast_message(get_status_payload())
        return

    # Start audio capture thread
    free_slot.reader_thread = threading.Thread(
        target=capture_audio,
        args=(free_slot, input_source, start_seconds, free_slot.is_live),
        daemon=True
    )
    free_slot.reader_thread.start()

async def disconnect_slot(slot_id: int):
    if slot_id < 0 or slot_id >= 5:
        return
    slot = slots[slot_id]
    if slot.active:
        slot.stop_event.set()
        slot.status = "Inactive"
        await broadcast_message(get_status_payload())

# Background Transcription Loop (Sequential GPU execution)
async def transcribe_loop():
    min_process_length = 8.0
    stable_margin = 3.0
    
    while True:
        try:
            for slot in slots:
                if not slot.active or slot.status != "Transcribing":
                    continue
                
                # Check buffer length
                with slot.buffer_lock:
                    current_len = len(slot.audio_buffer)
                buffer_duration = current_len / 32000.0  # 16kHz 16-bit mono = 32KB/sec
                
                # Check if it's time to transcribe
                time_since_last = time.time() - slot.last_transcribe_time
                if buffer_duration >= 30.0:
                    slot.last_transcribe_time = time.time()
                    # Copy 30 seconds block
                    with slot.buffer_lock:
                        audio_copy = bytes(slot.audio_buffer[:30 * 32000])
                    audio_np = np.frombuffer(audio_copy, dtype=np.int16).astype(np.float32) / 32768.0
                    
                    # Run GPU inference in executor
                    loop = asyncio.get_running_loop()
                    segments = await loop.run_in_executor(None, lambda: list(model.transcribe(audio_np, beam_size=5)[0]))
                    
                    if segments:
                        cut_time = max(seg.end for seg in segments)
                        cut_time = max(cut_time, 25.0)
                    else:
                        segments = []
                        cut_time = 30.0
                        
                    # Process segments
                    for seg in segments:
                        start_abs = slot.offset_seconds + seg.start
                        end_abs = slot.offset_seconds + seg.end
                        time_str = format_timestamp(start_abs)
                        text_val = seg.text.strip()
                        
                        if text_val:
                            # Send via WS
                            await broadcast_message({
                                "type": "subtitle",
                                "slot_id": slot.slot_id,
                                "timestamp": time_str,
                                "text": text_val
                            })
                            slot.gemini_text_buffer.append(text_val)
                            slot.history_text += " " + text_val
                            
                    # Discard processed audio
                    cut_bytes = int(cut_time * 32000.0)
                    cut_bytes = (cut_bytes // 2) * 2
                    with slot.buffer_lock:
                        slot.audio_buffer = slot.audio_buffer[cut_bytes:]
                    slot.offset_seconds += cut_time
                    
                elif buffer_duration >= min_process_length or (buffer_duration > 0 and time_since_last > 3.0):
                    slot.last_transcribe_time = time.time()
                    
                    with slot.buffer_lock:
                        audio_copy = bytes(slot.audio_buffer)
                    audio_np = np.frombuffer(audio_copy, dtype=np.int16).astype(np.float32) / 32768.0
                    
                    # Run GPU inference in executor
                    loop = asyncio.get_running_loop()
                    segments = await loop.run_in_executor(None, lambda: list(model.transcribe(audio_np, beam_size=5)[0]))
                    
                    final_segments = []
                    cut_time = 0.0
                    for seg in segments:
                        if seg.end < (buffer_duration - stable_margin):
                            final_segments.append(seg)
                            cut_time = max(cut_time, seg.end)
                            
                    if not segments and buffer_duration > 15.0:
                        cut_time = buffer_duration - 2.0
                        
                    for seg in final_segments:
                        start_abs = slot.offset_seconds + seg.start
                        end_abs = slot.offset_seconds + seg.end
                        time_str = format_timestamp(start_abs)
                        text_val = seg.text.strip()
                        
                        if text_val:
                            await broadcast_message({
                                "type": "subtitle",
                                "slot_id": slot.slot_id,
                                "timestamp": time_str,
                                "text": text_val
                            })
                            slot.gemini_text_buffer.append(text_val)
                            slot.history_text += " " + text_val

                    if cut_time > 0.0:
                        cut_bytes = int(cut_time * 32000.0)
                        cut_bytes = (cut_bytes // 2) * 2
                        with slot.buffer_lock:
                            slot.audio_buffer = slot.audio_buffer[cut_bytes:]
                        slot.offset_seconds += cut_time
            
            # Prevent CPU pinning
            await asyncio.sleep(0.5)
        except Exception as e:
            print(f"Error in transcription loop: {e}")
            await asyncio.sleep(1)

# Background Gemini Trade Detector Loop
async def gemini_loop():
    import re
    while True:
        try:
            for slot in slots:
                if not slot.active or slot.status != "Transcribing":
                    continue
                
                # Check if 30 seconds have passed since last run
                if time.time() - slot.last_gemini_run_time >= 30.0:
                    slot.last_gemini_run_time = time.time()
                    
                    # Collect text
                    new_text = " ".join(slot.gemini_text_buffer).strip()
                    slot.gemini_text_buffer.clear()
                    
                    # Keep history manageable (last 300 words)
                    words = slot.history_text.split()
                    if len(words) > 300:
                        slot.history_text = " ".join(words[-300:])
                        
                    text_to_analyze = slot.history_text
                    
                    if not new_text:
                        continue # No new audio segments to analyze
                        
                    # Show indicator on UI
                    await broadcast_message({
                        "type": "gemini_status",
                        "slot_id": slot.slot_id,
                        "active": True
                    })
                    
                    # Run Trade Detection
                    if has_gemini and gemini_client:
                        # Call Real Gemini API in executor
                        loop = asyncio.get_running_loop()
                        try:
                            prompt = (
                                "You are an automated trading signal extractor. Analyze the provided transcript from a live trading video.\n"
                                "Determine if the speaker is recommending a trade entry (Buy/Long or Sell/Short) for a specific asset.\n"
                                "Only return trade_detected=true if the speaker is giving a specific trade call (Buy/Sell) with entry price, target price, or stop loss.\n"
                                "If it is general market discussion, set trade_detected=false.\n\n"
                                f"Transcript:\n{text_to_analyze}"
                            )
                            
                            # Broadcast prompt before calling Gemini
                            await broadcast_message({
                                "type": "gemini_debug",
                                "slot_id": slot.slot_id,
                                "prompt": prompt,
                                "response": "Waiting for Gemini API response..."
                            })
                            
                            response = await loop.run_in_executor(None, lambda: gemini_client.models.generate_content(
                                model='gemini-3.1-flash-lite',
                                contents=prompt,
                                config=types.GenerateContentConfig(
                                    response_mime_type="application/json",
                                    response_schema=TradeAlert,
                                ),
                            ))
                            
                            # Broadcast response on success
                            await broadcast_message({
                                "type": "gemini_debug",
                                "slot_id": slot.slot_id,
                                "prompt": prompt,
                                "response": response.text
                            })
                            
                            data = json.loads(response.text)
                            if data.get("trade_detected"):
                                await broadcast_message({
                                    "type": "trade_alert",
                                    "slot_id": slot.slot_id,
                                    "stream_title": slot.title,
                                    "asset": data.get("asset"),
                                    "direction": data.get("direction"),
                                    "entry_price": data.get("entry_price"),
                                    "target_price": data.get("target_price"),
                                    "stop_loss": data.get("stop_loss"),
                                    "confidence": data.get("confidence"),
                                    "reasoning": data.get("reasoning")
                                })
                                # Trigger Telegram notification
                                asyncio.create_task(send_telegram_alert(
                                    stream_title=slot.title,
                                    asset=data.get("asset"),
                                    direction=data.get("direction"),
                                    entry_price=data.get("entry_price"),
                                    target_price=data.get("target_price"),
                                    stop_loss=data.get("stop_loss"),
                                    confidence=data.get("confidence"),
                                    reasoning=data.get("reasoning")
                                ))
                        except Exception as ge:
                            print(f"Gemini API Execution Error for slot {slot.slot_id}: {ge}")
                            await broadcast_message({
                                "type": "gemini_debug",
                                "slot_id": slot.slot_id,
                                "prompt": text_to_analyze,
                                "response": f"Gemini API Error: {ge}"
                            })
                    else:
                        # Fallback Mock / Regex mode (For testing without Gemini API Key)
                        # Detect pattern like: Buy BTC target 100k sl 90k
                        lower_text = text_to_analyze.lower()
                        buy_match = re.search(r'\b(buy|long|entry)\s+([a-z0-9]+)', lower_text)
                        sell_match = re.search(r'\b(sell|short)\s+([a-z0-9]+)', lower_text)
                        
                        if buy_match or sell_match:
                            direction = "BUY" if buy_match else "SELL"
                            match = buy_match if buy_match else sell_match
                            asset = match.group(2).upper()
                            
                            # Simple regex extraction for sl and target
                            target_match = re.search(r'(target|tp|take profit|goal)\s+([0-9a-z\.\$]+)', lower_text)
                            sl_match = re.search(r'(stop loss|sl|stop)\s+([0-9a-z\.\$]+)', lower_text)
                            entry_match = re.search(r'(entry|at|around)\s+([0-9a-z\.\$]+)', lower_text)
                            
                            target_val = target_match.group(2) if target_match else "N/A"
                            sl_val = sl_match.group(2) if sl_match else "N/A"
                            entry_val = entry_match.group(2) if entry_match else "Current Price"
                            
                            mock_prompt = f"Regex Scan for Buy/Sell keywords in:\n{text_to_analyze}"
                            mock_response = json.dumps({
                                "trade_detected": True,
                                "asset": asset,
                                "direction": direction,
                                "entry_price": entry_val,
                                "target_price": target_val,
                                "stop_loss": sl_val,
                                "confidence": "HIGH (Mock Detection)",
                                "reasoning": f"Regex matched pattern: '{match.group(0)}'"
                            }, indent=2)
                            
                            await broadcast_message({
                                "type": "gemini_debug",
                                "slot_id": slot.slot_id,
                                "prompt": mock_prompt,
                                "response": mock_response
                            })
                            
                            await broadcast_message({
                                "type": "trade_alert",
                                "slot_id": slot.slot_id,
                                "stream_title": slot.title,
                                "asset": asset,
                                "direction": direction,
                                "entry_price": entry_val,
                                "target_price": target_val,
                                "stop_loss": sl_val,
                                "confidence": "HIGH (Mock Detection)",
                                "reasoning": f"Mock detected pattern: '{match.group(0)}' in transcript."
                            })
                            
                            # Trigger Telegram notification (for testing)
                            asyncio.create_task(send_telegram_alert(
                                stream_title=slot.title,
                                asset=asset,
                                direction=direction,
                                entry_price=entry_val,
                                target_price=target_val,
                                stop_loss=sl_val,
                                confidence="HIGH (Mock Detection)",
                                reasoning=f"Mock pattern matched: '{match.group(0)}' in transcript."
                            ))
                            
                    # Turn off indicator on UI
                    await broadcast_message({
                        "type": "gemini_status",
                        "slot_id": slot.slot_id,
                        "active": False
                    })
                    
            await asyncio.sleep(1)
        except Exception as e:
            print(f"Error in Gemini loop: {e}")
            await asyncio.sleep(2)

# Start background services on startup
@app.on_event("startup")
async def startup_event():
    asyncio.create_task(transcribe_loop())
    asyncio.create_task(gemini_loop())
    print("\n" + "="*80)
    print("Web dashboard is starting at: http://localhost:8000")
    print("="*80 + "\n")

@app.on_event("shutdown")
def shutdown_event():
    # Clean up all slots
    for slot in slots:
        slot.stop_event.set()
        if slot.process and slot.process.poll() is None:
            slot.process.terminate()
        if slot.temp_file and os.path.exists(slot.temp_file):
            try: os.remove(slot.temp_file)
            except: pass

if __name__ == '__main__':
    # Start FastAPI server on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
