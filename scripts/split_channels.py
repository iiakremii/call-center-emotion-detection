# split_channels.py
# Splits a stereo call recording into two mono files
# Channel 0 = one speaker (usually caller)
# Channel 1 = other speaker (usually agent)
# Then we only run emotion detection on the caller channel

import os
import sys
import subprocess
import numpy as np
import soundfile as sf

def split_channels(input_path, output_dir=None):
    if output_dir is None:
        output_dir = os.path.dirname(input_path)

    basename = os.path.splitext(os.path.basename(input_path))[0]
    
    # ── Convert ulaw/telephone format to standard PCM first ──
    # ulaw is a telephone codec — ffmpeg handles it correctly
    temp_path = os.path.join(output_dir, f"{basename}_temp.wav")
    
    print(f"  Converting from telephone format (ulaw) to PCM...")
    import subprocess
    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", input_path,
        "-acodec", "pcm_s16le",  # convert to standard 16-bit PCM
        "-ar", "16000",           # resample to 16kHz while we're at it
        temp_path
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"  ERROR: ffmpeg failed")
        print(result.stderr)
        return None, None

    print(f"  Converted successfully")

    # Now load the converted file normally
    audio, sr = sf.read(temp_path)
    
    # Check channels
    if audio.ndim == 1:
        print(f"  WARNING: Audio is mono after conversion — cannot split channels")
        # Save as caller only
        path_ch0 = os.path.join(output_dir, f"{basename}_caller.wav")
        sf.write(path_ch0, audio, sr)
        os.remove(temp_path)
        return path_ch0, None

    if audio.shape[1] != 2:
        print(f"  WARNING: {audio.shape[1]} channels found — expected 2")
        os.remove(temp_path)
        return None, None

    # Split channels
    channel_0 = audio[:, 0]
    channel_1 = audio[:, 1]

    path_ch0 = os.path.join(output_dir, f"{basename}_caller.wav")
    path_ch1 = os.path.join(output_dir, f"{basename}_agent.wav")

    sf.write(path_ch0, channel_0, sr)
    sf.write(path_ch1, channel_1, sr)

    # Cleanup temp file
    os.remove(temp_path)

    duration = len(audio) / sr
    print(f"  Duration:    {duration:.1f} seconds")
    print(f"  Sample rate: {sr}Hz")
    print(f"  Channels:    {audio.shape[1]}")
    print(f"  Saved caller → {path_ch0}")
    print(f"  Saved agent  → {path_ch1}")

    return path_ch0, path_ch1


def split_all_calls(raw_calls_dir="data/raw_calls"):
    """
    Processes all WAV files in the raw_calls folder.
    Saves caller and agent channels to data/processed_calls/
    """
    output_dir = "data/processed_calls"
    os.makedirs(output_dir, exist_ok=True)

    wav_files = [
        f for f in os.listdir(raw_calls_dir)
        if f.endswith(".wav") and "_caller" not in f and "_agent" not in f
    ]

    if not wav_files:
        print(f"No WAV files found in {raw_calls_dir}")
        return []

    print(f"Found {len(wav_files)} call files\n")
    print("="*50)

    caller_files = []
    for wav_file in sorted(wav_files):
        input_path = os.path.join(raw_calls_dir, wav_file)
        print(f"\nProcessing: {wav_file}")
        caller_path, agent_path = split_channels(input_path, output_dir)
        if caller_path:
            caller_files.append(caller_path)
        print("-"*50)

    print(f"\nDone. {len(caller_files)} caller files saved to {output_dir}/")
    print("\nCaller files ready for analysis:")
    for f in caller_files:
        print(f"  {f}")

    return caller_files


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Single file mode
        # Usage: python scripts\split_channels.py data\raw_calls\call1.wav
        input_path = sys.argv[1]
        out_dir = "data/processed_calls"
        os.makedirs(out_dir, exist_ok=True)
        split_channels(input_path, out_dir)
    else:
        # Batch mode — process all files in data/raw_calls/
        split_all_calls()

