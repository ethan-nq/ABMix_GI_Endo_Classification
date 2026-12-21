"""Decode endoscopy / action videos into a frame cache for cross-frame pre-training.

usage:
  prep_video_frames.py hk_video   [--fps 3]      HyperKvasir labelled videos (374 colonoscopy/gastroscopy videos)
  prep_video_frames.py kc_video   [--fps 5]      Kvasir-Capsule unlabelled videos (one video frame = one capsule frame; 5 = every 6th frame)
  prep_video_frames.py ucf101     [--per_clip 8] UCF101 clips (8 frames per clip, uniformly spaced)

Output: data/cache/<name>_256.u8 (N, 256, 256, 3) + data/cache/<name>_meta.csv with
idx, video_id, frame_idx (index in the decoded stream), t_sec, brightness, sharpness, phash.
Frames keep their temporal order inside each video, so neighbours are contiguous in the memmap.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from prep_common import CACHE, DATA, SIZE, concat_parts, phash64, quality, write_csv  # noqa: E402

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")


def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate,nb_frames,duration:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    dur = float(s.get("duration") or d["format"]["duration"])
    return fps, dur


def decode(path, vf, passthrough=False):
    """Decode with an ffmpeg filter graph to raw RGB frames of SIZE x SIZE. With passthrough, frames dropped by a
    select filter are not re-inserted as duplicates to keep a constant output rate."""
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-threads", "2", "-i", path, "-vf",
           f"{vf},scale={SIZE}:{SIZE}:flags=bicubic"] + (["-fps_mode", "passthrough"] if passthrough else []) + \
          ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, SIZE, SIZE, 3)


def work(job):
    vid, path, mode, param, tmp = job
    out = os.path.join(tmp, f"{vid}.npy")
    meta = os.path.join(tmp, f"{vid}.json")
    if os.path.exists(out) and os.path.exists(meta):
        return vid
    try:
        fps, dur = probe(path)
        if mode == "fps":  # fixed sampling rate in frames per second
            fr = decode(path, f"fps={param}")
            t = (np.arange(len(fr)) + 0.5) / param
        else:  # 'clip': `param` frames uniformly spaced over the clip
            n_src = max(1, int(round(fps * dur)))
            sel = np.unique(np.linspace(0, n_src - 1, param).round().astype(int))
            expr = "+".join(f"eq(n\\,{k})" for k in sel)
            fr = decode(path, f"select='{expr}'", passthrough=True)
            if len(fr) > len(sel):  # fewer is possible when fps * duration overestimates the last frame index
                raise RuntimeError(f"decoded {len(fr)} frames, expected at most {len(sel)}")
            t = sel[: len(fr)] / fps
        q = [quality(f) for f in fr]
        ph = [int(phash64(f)) for f in fr]
        np.save(out + ".tmp.npy", np.ascontiguousarray(fr))
        os.replace(out + ".tmp.npy", out)
        with open(meta, "w") as f:
            json.dump({"fps": fps, "dur": dur, "t": [float(x) for x in t], "q": q, "ph": ph}, f)
    except Exception as e:  # report and continue; the video is listed as failed
        print(f"FAILED {vid}: {e}", flush=True)
        return None
    return vid


def videos(name):
    if name == "hk_video":
        root = os.path.join(DATA, "hyperkvasir", "labeled-videos")
        return [(os.path.splitext(os.path.basename(p))[0], p) for p in sorted(glob.glob(os.path.join(root, "*", "*", "*", "*.avi")))]
    if name == "kc_video":
        root = os.path.join(DATA, "raw", "kvasir_capsule", "unlabeled_videos")
        return [(os.path.splitext(os.path.basename(p))[0], p) for p in sorted(glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True))]
    if name == "ucf101":
        root = glob.glob(os.path.join(DATA, "raw", "ucf101", "**", "UCF-101"), recursive=True)[0]
        return [(os.path.splitext(os.path.basename(p))[0], p) for p in sorted(glob.glob(os.path.join(root, "*", "*.avi")))]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["hk_video", "kc_video", "ucf101"])
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--per_clip", type=int, default=8)
    ap.add_argument("--workers", type=int, default=40)
    a = ap.parse_args()
    vids = videos(a.name)
    print(a.name, len(vids), "videos", flush=True)
    if a.name == "ucf101":
        mode, param = "clip", a.per_clip
    else:
        mode, param = "fps", a.fps or {"hk_video": 3.0, "kc_video": 5.0}[a.name]
    tmp = os.path.join(CACHE, f"_tmp_{a.name}")
    os.makedirs(tmp, exist_ok=True)
    jobs = [(v, p, mode, param, tmp) for v, p in vids]
    ok = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(work, jobs)):
            if r is not None:
                ok.append(r)
            if k % 50 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    order = [v for v, _ in vids if v in set(ok)]
    offs, ns = concat_parts([os.path.join(tmp, f"{v}.npy") for v in order], os.path.join(CACHE, f"{a.name}_256.u8"))
    rows = []
    src = dict(vids)
    for v, off, n in zip(order, offs, ns):
        m = json.load(open(os.path.join(tmp, f"{v}.json")))
        rel = os.path.relpath(src[v], DATA)
        for i in range(n):
            rows.append(dict(idx=off + i, video_id=v, frame_idx=i, t_sec=round(m["t"][i], 3),
                             brightness=round(m["q"][i][0], 4), sharpness=round(m["q"][i][1], 4),
                             phash=m["ph"][i], src=rel, fps=round(m["fps"], 3)))
    write_csv(os.path.join(CACHE, f"{a.name}_meta.csv"), rows,
              ["idx", "video_id", "frame_idx", "t_sec", "brightness", "sharpness", "phash", "src", "fps"])
    print(f"done {a.name}: {len(order)}/{len(vids)} videos, {len(rows)} frames", flush=True)


if __name__ == "__main__":
    main()
