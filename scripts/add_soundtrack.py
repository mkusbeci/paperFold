"""Lay music (e.g. from Suno) under a promo video: one track, or several chained with crossfades.

    uv run python scripts/add_soundtrack.py VIDEO.mp4 TRACK.mp3 [TRACK2.mp3 ...] [--switch 150[,240]]
                                            [--chapters VIDEO_chapters.json --switch-chapters 6]
                                            [--xfade 4] [--start 0[,0]] [--fade-in 0.5] [--fade-out 3]
                                            [--gain-db 0] [--lufs -16] [--out OUT.mp4]

* video stream is copied (no re-encode), audio cut to the video length
* several tracks: track k plays from switch[k-1] to switch[k] (video time), crossfaded over --xfade seconds.
  Switch times come from --switch, or from chapter start times (--chapters + --switch-chapters numbers,
  e.g. the ``*_chapters.json`` written by scripts/final_video.py); default: equal parts
* --start skips the first seconds of each track (comma-separated per track; begin on a downbeat)
* fade in/out, loudness normalised (EBU R128, default -16 LUFS: LinkedIn / mobile)
* writes VIDEO_music.mp4 next to the video unless --out is given
"""
import argparse
import json
import subprocess
from pathlib import Path


def duration(path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("tracks", nargs="+")
    ap.add_argument("--switch", default=None, help="comma-separated video times [s] where the next track starts")
    ap.add_argument("--chapters", default=None, help="chapters json (final_video.py) to take switch times from")
    ap.add_argument("--switch-chapters", default=None, help="comma-separated chapter numbers that start a new track")
    ap.add_argument("--xfade", type=float, default=4.0)
    ap.add_argument("--start", default="0")
    ap.add_argument("--fade-in", type=float, default=0.5)
    ap.add_argument("--fade-out", type=float, default=3.0)
    ap.add_argument("--gain-db", type=float, default=0.0)
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    video = Path(a.video)
    out = Path(a.out) if a.out else video.with_name(video.stem + "_music.mp4")
    d = duration(video)
    n = len(a.tracks)
    starts = [float(x) for x in a.start.split(",")]
    starts += [starts[-1] if len(starts) == 1 else 0.0] * (n - len(starts))
    if n == 1:
        sw = []
    elif a.switch:
        sw = [float(x) for x in a.switch.split(",")]
    elif a.chapters and a.switch_chapters:
        ch = json.loads(Path(a.chapters).read_text())["chapters"]
        nums = [int(x) for x in a.switch_chapters.split(",")]
        sw = [next(c["t"] for c in ch if c["num"] == k) for k in nums]
    else:
        sw = [d * k / n for k in range(1, n)]
    assert len(sw) == n - 1, "need one switch time per additional track"
    bounds = [0.0] + sw + [d]
    X = a.xfade if n > 1 else 0.0
    inputs = ["-i", str(video)]
    parts = []
    for k, tr in enumerate(a.tracks):
        need = bounds[k + 1] - bounds[k] + (X if k < n - 1 else 0.0)
        avail = duration(tr) - starts[k]
        if avail < need:
            print(f"warning: {tr} is {avail:.1f} s after --start, segment needs {need:.1f} s (it will end early)")
        inputs += ["-ss", f"{starts[k]}", "-i", str(tr)]
        parts.append(f"[{k + 1}:a]atrim=0:{need:.3f},asetpts=PTS-STARTPTS,aformat=sample_rates=44100:channel_layouts=stereo[s{k}]")
    chain = "s0"
    for k in range(1, n):
        parts.append(f"[{chain}][s{k}]acrossfade=d={X}:c1=tri:c2=tri[x{k}]")
        chain = f"x{k}"
    fo = max(0.0, d - a.fade_out)
    parts.append(f"[{chain}]atrim=0:{d:.3f},afade=t=in:st=0:d={a.fade_in},afade=t=out:st={fo:.3f}:d={a.fade_out},"
                 f"volume={a.gain_db}dB,loudnorm=I={a.lufs}:TP=-1.5:LRA=11[m]")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(parts), "-map", "0:v",
           "-map", "[m]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
           str(out)]
    subprocess.run(cmd, check=True)
    print("written", out, "switch times", [round(x, 1) for x in sw])


if __name__ == "__main__":
    main()
