"""Lay a music track (e.g. from Suno) under a promo video.

    uv run python scripts/add_soundtrack.py VIDEO.mp4 TRACK.mp3 [--start 0] [--fade-in 0.5] [--fade-out 3]
                                            [--gain-db 0] [--lufs -16] [--out OUT.mp4]

* video stream is copied (no re-encode), audio cut to the video length
* --start skips the first seconds of the track (begin on a downbeat)
* fade in/out, loudness normalised (EBU R128, default -16 LUFS: LinkedIn / mobile)
* writes VIDEO_music.mp4 next to the video unless --out is given
"""
import argparse
import subprocess
from pathlib import Path


def duration(path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("track")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--fade-in", type=float, default=0.5)
    ap.add_argument("--fade-out", type=float, default=3.0)
    ap.add_argument("--gain-db", type=float, default=0.0)
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    video = Path(a.video)
    out = Path(a.out) if a.out else video.with_name(video.stem + "_music.mp4")
    d = duration(video)
    fo = max(0.0, d - a.fade_out)
    af = (f"atrim=0:{d:.3f},asetpts=PTS-STARTPTS,afade=t=in:st=0:d={a.fade_in},"
          f"afade=t=out:st={fo:.3f}:d={a.fade_out},volume={a.gain_db}dB,"
          f"loudnorm=I={a.lufs}:TP=-1.5:LRA=11")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-ss", f"{a.start}", "-i", str(a.track),
           "-filter_complex", f"[1:a]{af}[m]", "-map", "0:v", "-map", "[m]", "-c:v", "copy", "-c:a", "aac",
           "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    print("written", out)


if __name__ == "__main__":
    main()
