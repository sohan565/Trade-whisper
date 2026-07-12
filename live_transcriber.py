import os
import sys
import site
import time
import subprocess
import threading
import argparse
import numpy as np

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

from faster_whisper import WhisperModel

def parse_time(time_str: str) -> float:
    """Parses a time string (HH:MM:SS, MM:SS, or seconds) into float seconds."""
    if not time_str:
        return 0.0
    try:
        parts = list(map(float, time_str.split(':')))
        if len(parts) == 1:
            return parts[0]
        elif len(parts) == 2:
            return parts[0] * 60 + parts[1]
        elif len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        else:
            raise ValueError()
    except Exception:
        raise ValueError(f"Invalid time format: '{time_str}'. Use HH:MM:SS, MM:SS, or raw seconds (e.g., 90).")

def format_timestamp(seconds: float, format_type: str) -> str:
    """Formats float seconds into SRT or VTT standard timestamp format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int(round((seconds - int(seconds)) * 1000))
    if milliseconds >= 1000:
        milliseconds = 999  # Clamp to avoid rounding overflow
    
    if format_type == 'srt':
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"
    else:  # vtt or default
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"

def write_subtitle_block(file, index: int, start: float, end: float, text: str, format_type: str):
    """Writes a single subtitle entry to the file."""
    start_str = format_timestamp(start, format_type)
    end_str = format_timestamp(end, format_type)
    if format_type == 'srt':
        file.write(f"{index}\n{start_str} --> {end_str}\n{text}\n\n")
    elif format_type == 'vtt':
        file.write(f"\n{start_str} --> {end_str}\n{text}\n")
    else:  # txt
        file.write(f"[{start_str} -> {end_str}] {text}\n")
    file.flush()

def get_video_info(url: str):
    """Retrieves video title and live status using yt-dlp."""
    print("Fetching video information from YouTube...")
    cmd = [
        'yt-dlp',
        '--no-cache-dir',
        '--js-runtimes', 'node',
        '--print', '%(is_live)s|%(title)s',
        '--no-warnings',
        url
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, encoding='utf-8')
        output = res.stdout.strip()
        if '|' in output:
            is_live_str, title = output.split('|', 1)
            is_live = is_live_str.lower() in ('true', 'yes', '1', 'live')
            return is_live, title
        else:
            return False, "subtitles"
    except Exception as e:
        print(f"Warning: Could not fetch video info via yt-dlp: {e}")
        return False, "subtitles"

def get_direct_audio_url(url: str) -> str:
    """Uses yt-dlp to obtain the direct streaming audio URL (mainly for live streams)."""
    print("Getting direct audio stream URL...")
    cmd = [
        'yt-dlp',
        '--no-cache-dir',
        '--js-runtimes', 'node',
        '-g',
        '-f', 'bestaudio',
        url
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception as e:
        print(f"Warning: Failed to fetch bestaudio format: {e}")
        print("Attempting to fetch default audio formats...")
        try:
            cmd = ['yt-dlp', '--no-cache-dir', '--js-runtimes', 'node', '-g', url]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return res.stdout.strip().split('\n')[0]
        except Exception as e2:
            print(f"Failed to fetch direct URL: {e2}")
            raise e2

def download_audio(url: str, output_path: str) -> bool:
    """Downloads the audio stream from YouTube to a local temporary file."""
    print("Downloading audio stream to local temporary file (this is very fast)...")
    cmd = [
        'yt-dlp',
        '--no-cache-dir',
        '--js-runtimes', 'node',
        '-f', 'ba[ext=m4a]/ba',
        '-o', output_path,
        '--no-warnings',
        url
    ]
    try:
        subprocess.run(cmd, check=True)
        return True
    except Exception as e:
        print(f"Error downloading audio: {e}")
        return False

def main():
    # Force standard output and error to use UTF-8 to prevent UnicodeEncodeError on Windows terminals
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Real-time YouTube live stream and video transcriber using faster-whisper.")
    parser.add_argument("url", help="YouTube video or live stream URL.")
    parser.add_argument("--model", default="large-v3", help="Whisper model to use (tiny, base, small, medium, large-v3, etc.).")
    parser.add_argument("--device", default="cuda", help="Computation device (cuda or cpu).")
    parser.add_argument("--compute_type", default="float16", help="Model precision/quantization (float16, int8_float16, int8).")
    parser.add_argument("--start-time", default=None, help="Start time to seek to (e.g. HH:MM:SS, MM:SS, or seconds). Only for recorded videos.")
    parser.add_argument("--output", default=None, help="Output file path for subtitles (defaults to video_title.format).")
    parser.add_argument("--format", default="vtt", choices=["srt", "vtt", "txt"], help="Subtitle format.")
    parser.add_argument("--language", default=None, help="Spoken language in the audio (optional, Whisper will auto-detect if omitted).")
    parser.add_argument("--vad", action="store_true", help="Enable Voice Activity Detection (VAD) filter (useful for clean speech, but may filter out speech in music or noisy environments).")
    args = parser.parse_args()

    # 1. Fetch metadata first to see if video is live/recorded and prompt user if needed
    is_live, title = get_video_info(args.url)
    
    start_time_seconds = 0.0
    temp_audio_file = None

    if not is_live:
        # Prompt user for start time if not provided
        if args.start_time is None:
            try:
                print(f"\nDetected recorded video: '{title}'")
                if sys.stdin.isatty():
                    user_input = input("Enter start timestamp to transcribe from (e.g. HH:MM:SS, MM:SS, or seconds) [Press Enter for beginning]: ").strip()
                    if user_input:
                        start_time_seconds = parse_time(user_input)
                        args.start_time = user_input
                    else:
                        args.start_time = "00:00:00"
                else:
                    args.start_time = "00:00:00"
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                sys.exit(0)
            except ValueError as e:
                print(e)
                sys.exit(1)
        else:
            start_time_seconds = parse_time(args.start_time)
            print(f"Seeking to specified start time: {args.start_time} ({start_time_seconds} seconds)")
        
        # Download recorded video audio to temporary file
        temp_audio_file = f"temp_audio_{int(time.time())}.m4a"
        if not download_audio(args.url, temp_audio_file):
            print("Failed to download video audio. Exiting.")
            sys.exit(1)
        input_source = temp_audio_file
    else:
        print(f"Detected live stream: '{title}'")
        # Get streaming URL for live stream
        try:
            input_source = get_direct_audio_url(args.url)
        except Exception:
            print("Could not retrieve live streaming URL. Exiting.")
            sys.exit(1)

    # 3. Load faster-whisper model
    print(f"\nInitializing faster-whisper '{args.model}' model on '{args.device}' with '{args.compute_type}' precision...")
    try:
        model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
        print("Model initialized successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        # Clean up temp file
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        sys.exit(1)

    # 4. Determine output filename
    out_filename = args.output
    if not out_filename:
        # Sanitize title for file system
        safe_title = "".join([c if c.isalnum() or c in (' ', '_', '-') else '' for c in title]).strip()
        safe_title = safe_title.replace(' ', '_')
        out_filename = f"{safe_title}.{args.format}"

    print(f"\nSubtitles will be saved to: {os.path.abspath(out_filename)}")
    
    # Initialize output file (overwrite/new file)
    with open(out_filename, 'w', encoding='utf-8') as f:
        if args.format == 'vtt':
            f.write("WEBVTT\n\n")

    # 5. Spawn ffmpeg to decode stream
    ffmpeg_cmd = ['ffmpeg', '-y', '-loglevel', 'quiet']
    if args.start_time:
        ffmpeg_cmd.extend(['-ss', args.start_time])
    ffmpeg_cmd.extend([
        '-i', input_source,
        '-vn',
        '-ac', '1',
        '-ar', '16000',
        '-f', 's16le',
        '-c:a', 'pcm_s16le',
        'pipe:1'
    ])

    print("Spawning ffmpeg stream decoder...")
    try:
        process = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"Error launching ffmpeg: {e}")
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        sys.exit(1)

    # 6. Start audio reader thread
    audio_buffer = bytearray()
    buffer_lock = threading.Lock()
    stop_event = threading.Event()

    def read_audio():
        # Read in 0.5-second chunks (16000 samples * 2 bytes/sample = 32000 bytes/second)
        chunk_size = 16000
        while not stop_event.is_set():
            try:
                data = process.stdout.read(chunk_size)
                if not data:
                    break
                with buffer_lock:
                    audio_buffer.extend(data)
            except Exception:
                break

    reader_thread = threading.Thread(target=read_audio, daemon=True)
    reader_thread.start()

    # 7. Transcription loop
    offset_seconds = start_time_seconds
    sub_index = 1
    
    print("\n--- Transcription Started ---")
    print("Press Ctrl+C to stop and save at any time.")
    print("-" * 50)

    stable_margin = 3.0       # Ignore segments within last 3 seconds of buffer as they might be cut off
    min_process_length = 8.0  # Wait for at least 8 seconds of audio before running inference
    
    last_transcribe_time = time.time()

    try:
        while True:
            # Check if subprocess has exited
            process_finished = (process.poll() is not None)
            
            with buffer_lock:
                current_len = len(audio_buffer)
            
            buffer_duration = current_len / 32000.0  # 32000 bytes per second

            # Chunk processing: If we have at least 30 seconds of audio, process it as a 30s block
            if buffer_duration >= 30.0:
                with buffer_lock:
                    audio_copy = bytes(audio_buffer[:30 * 32000])

                audio_np = np.frombuffer(audio_copy, dtype=np.int16).astype(np.float32) / 32768.0

                # Run whisper inference on 30s block
                segments, _ = model.transcribe(
                    audio_np,
                    vad_filter=args.vad,
                    beam_size=5,
                    language=args.language
                )
                
                segments_list = list(segments)

                if segments_list:
                    final_segments = segments_list
                    cut_time = max(seg.end for seg in final_segments)
                    cut_time = max(cut_time, 25.0)  # Make sure we slide forward at least 25s to avoid getting stuck
                else:
                    final_segments = []
                    cut_time = 30.0  # Silence block, skip whole 30s

                # Write stable segments to output
                if final_segments:
                    with open(out_filename, 'a', encoding='utf-8') as f:
                        for seg in final_segments:
                            start_abs = offset_seconds + seg.start
                            end_abs = offset_seconds + seg.end

                            start_str = format_timestamp(start_abs, args.format)
                            end_str = format_timestamp(end_abs, args.format)
                            print(f"[{start_str} -> {end_str}] {seg.text.strip()}")

                            write_subtitle_block(f, sub_index, start_abs, end_abs, seg.text.strip(), args.format)
                            sub_index += 1

                # Slide the buffer forward by discarding processed audio
                cut_bytes = int(cut_time * 32000.0)
                cut_bytes = (cut_bytes // 2) * 2  # Align to 16-bit boundary
                with buffer_lock:
                    audio_buffer = audio_buffer[cut_bytes:]
                offset_seconds += cut_time
                
                # Immediately continue loop to process next chunk (no sleep)
                continue

            # Process remainder under normal/streaming conditions
            elif process_finished or buffer_duration >= min_process_length or (buffer_duration > 0 and time.time() - last_transcribe_time > 3.0):
                last_transcribe_time = time.time()

                with buffer_lock:
                    if len(audio_buffer) == 0:
                        if process_finished:
                            break
                        time.sleep(0.5)
                        continue
                    audio_copy = bytes(audio_buffer)

                audio_np = np.frombuffer(audio_copy, dtype=np.int16).astype(np.float32) / 32768.0

                # Run whisper inference
                segments, _ = model.transcribe(
                    audio_np,
                    vad_filter=args.vad,
                    beam_size=5,
                    language=args.language
                )
                
                segments_list = list(segments)

                if process_finished:
                    final_segments = segments_list
                    cut_time = buffer_duration
                else:
                    final_segments = []
                    cut_time = 0.0

                    for seg in segments_list:
                        if seg.end < (buffer_duration - stable_margin):
                            final_segments.append(seg)
                            cut_time = max(cut_time, seg.end)

                    # Silence handling: if no segments are detected in a long silence, discard the processed audio
                    if not segments_list and buffer_duration > 15.0:
                        cut_time = buffer_duration - 2.0

                # Write stable segments to output
                if final_segments:
                    with open(out_filename, 'a', encoding='utf-8') as f:
                        for seg in final_segments:
                            start_abs = offset_seconds + seg.start
                            end_abs = offset_seconds + seg.end

                            start_str = format_timestamp(start_abs, args.format)
                            end_str = format_timestamp(end_abs, args.format)
                            print(f"[{start_str} -> {end_str}] {seg.text.strip()}")

                            write_subtitle_block(f, sub_index, start_abs, end_abs, seg.text.strip(), args.format)
                            sub_index += 1

                # Slide the buffer forward
                if cut_time > 0.0:
                    cut_bytes = int(cut_time * 32000.0)
                    cut_bytes = (cut_bytes // 2) * 2
                    
                    with buffer_lock:
                        audio_buffer = audio_buffer[cut_bytes:]
                    offset_seconds += cut_time

                if process_finished:
                    break

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nTranscription stopped by user request.")
    finally:
        print("\nCleaning up processes...")
        stop_event.set()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
        
        # Clean up temp file
        if temp_audio_file and os.path.exists(temp_audio_file):
            try:
                os.remove(temp_audio_file)
                print(f"Removed temporary audio file: {temp_audio_file}")
            except Exception as e:
                print(f"Warning: Could not remove temporary file {temp_audio_file}: {e}")
                
        print(f"Finished. Output file: {os.path.abspath(out_filename)}")

if __name__ == '__main__':
    main()
