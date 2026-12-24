"""
make_codec_copy.py  (Windows/Mac/Linux)

Builds data_wa/ from data/:
  - ai_generated/ : every clip re-encoded through Opus (like WhatsApp), saved as 16 kHz mono WAV
  - real/, voice_changer/, mimicry/ : copied unchanged
Original data/ is never modified.

Usage:  python make_codec_copy.py
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

SRC, DST = "data", "data_wa"
AUDIO = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus")
BITRATE = "24k"  # WhatsApp voice notes are low-bitrate Opus


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("ffmpeg not found. Install it and make sure `ffmpeg -version` works.")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-400:])


def main():
    ff = ffmpeg_exe()
    for cls in ("real", "voice_changer", "mimicry"):
        s, d = os.path.join(SRC, cls), os.path.join(DST, cls)
        os.makedirs(d, exist_ok=True)
        if os.path.isdir(s):
            for f in os.listdir(s):
                if f.lower().endswith(AUDIO):
                    shutil.copy2(os.path.join(s, f), os.path.join(d, f))
    out_dir = os.path.join(DST, "ai_generated")
    os.makedirs(out_dir, exist_ok=True)
    files = [p for p in glob.glob(os.path.join(SRC, "ai_generated", "*"))
             if p.lower().endswith(AUDIO)]
    ok = 0
    with tempfile.TemporaryDirectory() as tmp:
        for p in files:
            base = os.path.splitext(os.path.basename(p))[0]
            t = os.path.join(tmp, "x.ogg")
            try:
                run([ff, "-y", "-i", p, "-ac", "1", "-c:a", "libopus", "-b:a", BITRATE, t])
                run([ff, "-y", "-i", t, "-ar", "16000", "-ac", "1",
                     os.path.join(out_dir, base + ".wav")])
                ok += 1
            except Exception as e:
                print(f"[error] {p}: {e}")
    print(f"Done. Re-encoded {ok}/{len(files)} AI clips -> {out_dir}")
    for cls in ("real", "ai_generated", "voice_changer", "mimicry"):
        print(f"  {cls}: {len(os.listdir(os.path.join(DST, cls)))} files")


if __name__ == "__main__":
    main()
