import os
import subprocess
import sys

def main():
    print("================================================================================")
    print("                       Starting TradeWhisper Server...                          ")
    print("================================================================================")
    
    # Determine the python executable inside the virtual environment
    if os.name == 'nt':
        python_exe = os.path.join("venv", "Scripts", "python.exe")
    else:
        python_exe = os.path.join("venv", "bin", "python")
        
    if not os.path.exists(python_exe):
        print(f"Error: Virtual environment python not found at '{python_exe}'.")
        print("Please make sure your 'venv' directory exists in the current folder.")
        input("\nPress Enter to exit...")
        sys.exit(1)
        
    script_path = "multi_stream_transcriber.py"
    if not os.path.exists(script_path):
        print(f"Error: Server script '{script_path}' not found in the current directory.")
        input("\nPress Enter to exit...")
        sys.exit(1)
        
    try:
        # Run the server script and stream its logs directly to output
        subprocess.run([python_exe, "-u", script_path], check=True)
    except KeyboardInterrupt:
        print("\nStopping TradeWhisper Server... Goodbye!")
    except Exception as e:
        print(f"\nServer exited with error: {e}")
        input("\nPress Enter to exit...")

if __name__ == "__main__":
    main()
