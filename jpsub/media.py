"""Local and SSH file access, and everything that runs ffmpeg."""
import json, re, shlex, subprocess, tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath

VIDEO_EXT = {".mkv", ".mp4", ".m4v", ".mov", ".webm", ".ts", ".m2ts", ".avi"}
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
remote_ffmpeg = ["ffmpeg"]          # set by --remote-ffmpeg; may carry an `env VAR=...` prefix


class MediaError(RuntimeError): pass


def quote(s):
    """Quote for any remote login shell. fish treats backslashes in '...' differently from sh, so refuse them."""
    if "\\" in s or "\n" in s: raise MediaError(f"backslash/newline in a remote name is not supported: {s!r}")
    return "'" + s.replace("'", "'\"'\"'") + "'"


@dataclass(frozen=True)
class Loc:
    host: str | None
    path: str

    @classmethod
    def parse(cls, s):
        m = re.fullmatch(r"([A-Za-z0-9_][\w.@-]*):(/.*)", s)
        if m and not Path(s).exists(): return cls(m[1], str(PurePosixPath(m[2])))
        if re.fullmatch(r"[A-Za-z0-9_][\w.@-]*:.*", s) and not Path(s).exists():
            raise MediaError(f"remote paths must be absolute, like host:/dir/video.mkv (got {s})")
        return cls(None, str(Path(s).expanduser().resolve()))

    def __str__(self): return f"{self.host}:{self.path}" if self.host else self.path
    @property
    def name(self): return PurePosixPath(self.path).name
    @property
    def stem(self): return PurePosixPath(self.path).stem
    @property
    def suffix(self): return PurePosixPath(self.path).suffix.lower()
    @property
    def parent(self): return Loc(self.host, str(PurePosixPath(self.path).parent))
    def __truediv__(self, n): return Loc(self.host, str(PurePosixPath(self.path) / n))


def argv(host, args):
    return [*SSH, host, " ".join(quote(a) for a in args)] if host else list(args)


def run(host, args, ok=(0,), **kw):
    r = subprocess.run(argv(host, args), capture_output=True, **{"stdin": subprocess.DEVNULL, **kw})
    if ok and r.returncode not in ok:
        raise MediaError(f"{'ssh ' + host + ': ' if host else ''}{args[0]} failed ({r.returncode}): {r.stderr.decode(errors='replace').strip()[-600:]}")
    return r


def test(loc, flag):
    r = run(loc.host, ["test", flag, loc.path], ok=(0, 1))      # ssh itself fails with 255, which raises
    return r.returncode == 0


def expand(loc):
    """A video, or every video directly inside a directory (one per name; an existing .mp4 yields to its original)."""
    if not test(loc, "-e"): raise MediaError(f"not found: {loc}")
    if not test(loc, "-d"): return [loc]
    names = run(loc.host, ["find", loc.path, "-maxdepth", "1", "-type", "f"]).stdout.decode().splitlines()
    best = {}
    for n in sorted(names):
        v = Loc(loc.host, n)
        if v.suffix in VIDEO_EXT and not v.name.startswith("."):
            if v.stem not in best or best[v.stem].suffix == ".mp4": best[v.stem] = v
    return list(best.values())


@lru_cache
def ffmpeg_works(host):
    r = run(host, [*tool(host), "-version"], ok=None)
    if r.returncode == 255 and host: raise MediaError(f"cannot connect to {host}: {r.stderr.decode(errors='replace').strip()}")
    return r.returncode == 0


def tool(host, name="ffmpeg"):
    if not host: return [name]
    return [*remote_ffmpeg[:-1], re.sub(r"ffmpeg(?=[^/]*$)", name, remote_ffmpeg[-1])]


def pipeline(cmds, stdout=None, check=True):
    """Run cmds joined by pipes without holding data in memory. Returns (last stdout bytes or None, [stderr])."""
    errs = [tempfile.TemporaryFile() for _ in cmds]; ps = []; prev = subprocess.DEVNULL
    for i, c in enumerate(cmds):
        last = i == len(cmds) - 1
        p = subprocess.Popen(c, stdin=prev, stdout=(stdout if last and stdout else subprocess.PIPE), stderr=errs[i])
        if prev is not subprocess.DEVNULL: prev.close()
        prev = p.stdout; ps.append(p)
    try: out = ps[-1].communicate()[0]
    except BaseException:
        for p in ps: p.kill()
        raise
    codes = [p.wait() for p in ps]; text = []
    for e in errs: e.seek(0); text.append(e.read().decode(errors="replace")); e.close()
    if check and any(codes):
        raise MediaError("; ".join(f"{Path(c[0]).name} exited {k}: {t.strip()[-500:]}" for c, k, t in zip(cmds, codes, text) if k))
    return out, text


def reader(loc):
    """How ffmpeg gets at a file: (host to run on, input argument, feeding command or None)."""
    if ffmpeg_works(loc.host): return loc.host, loc.path, None
    if not loc.host: raise MediaError("ffmpeg is not installed on this machine")
    if not ffmpeg_works(None): raise MediaError("no working ffmpeg on this machine or on " + loc.host)
    return None, "pipe:0", argv(loc.host, ["cat", loc.path])


def probe(loc):
    host, src, feed = reader(loc)
    cmd = argv(host, [*tool(host, "ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", src])
    out, err = pipeline([feed, cmd] if feed else [cmd], check=False)     # ffprobe closes the pipe early: feed may "fail"
    info = json.loads(out or b"{}")
    if not info.get("streams"):
        hint = " (an MP4 with its index at the end cannot be read through a pipe; it needs ffmpeg on that host)" if feed else ""
        raise MediaError(f"cannot read {loc}{hint}: {err[-1].strip()[-300:]}")
    v = next((s for s in info["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
              and s["codec_name"] not in ("mjpeg", "png")), None)
    aud = [s for s in info["streams"] if s["codec_type"] == "audio"]
    a = next((s for s in aud if s.get("tags", {}).get("language") in ("jpn", "ja")), aud[0] if aud else None)
    if not a: raise MediaError(f"no audio track in {loc}")
    return dict(video=v, audio=a, duration=float(info["format"].get("duration") or 0), container=info["format"]["format_name"])


def extract_audio(src, info, out):
    """Only 16 kHz mono audio is stored here. With ffmpeg on the source host, only audio crosses the network."""
    host, inp, feed = reader(src); part = out.with_suffix(".part")
    cmd = argv(host, [*tool(host), "-nostdin", "-v", "error", "-i", inp, "-map", f"0:{info['audio']['index']}", "-vn",
                      "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", "-f", "flac", "pipe:1"])
    with open(part, "wb") as f: pipeline([feed, cmd] if feed else [cmd], stdout=f)
    part.rename(out)


def load_audio(path):
    import numpy as np
    b, _ = pipeline([["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"]])
    return np.frombuffer(b, np.float32)


def video_playable(v): return v["codec_name"] == "h264" and v.get("pix_fmt") in ("yuv420p", "yuvj420p")


def playable(src, info):
    """True when browsers can already play the file as it is."""
    return src.suffix in (".mp4", ".m4v") and (not info["video"] or video_playable(info["video"])) and info["audio"]["codec_name"] in ("aac", "mp3")


def free_bytes(d):
    return int(run(d.host, ["df", "-Pk", d.path]).stdout.decode().splitlines()[-1].split()[-3]) * 1024


def size(loc):
    return int(run(loc.host, ["wc", "-c", loc.path]).stdout.split()[0]) if not loc.host else \
        int(run(loc.host, ["ls", "-lnd", loc.path]).stdout.split()[4])


def convert(src, info, dst, log=print):
    """Write dst (MP4). Runs beside the video when source and destination share a host with a working ffmpeg;
    otherwise streams through this machine without storing the video here."""
    v, a = info["video"], info["audio"]
    if not v: raise MediaError(f"no video track in {src}")
    if test(dst, "-e"): log(f"  {dst} exists, kept"); return
    copy = video_playable(v); need = int(size(src) * 1.02) + 50_000_000
    if free_bytes(dst.parent) < need: raise MediaError(f"not enough space at {dst.parent}: need about {need / 1e9:.1f} GB")
    part = dst.parent / f".{dst.stem}.mp4.part"
    if src.host == dst.host and ffmpeg_works(src.host): host, inp, feed, direct = src.host, src.path, None, True
    else:
        if not ffmpeg_works(None): raise MediaError("ffmpeg is needed on this machine to stream the video")
        host, direct = None, not dst.host
        inp, feed = ("pipe:0", argv(src.host, ["cat", src.path])) if src.host else (src.path, None)
    log(f"  running on {host or 'this machine'}, video {'copied' if copy else 're-encoded to H.264'}"
        + ("" if direct else ", streamed (fragmented MP4: seeking may be slower in some players)"))
    hashing = copy and "mpegts" not in info["container"]       # TS stores packets differently, so hashes would never match
    with tempfile.NamedTemporaryFile() as h:
        cmd = [*tool(host), "-nostdin", "-v", "error", "-y", "-i", inp, "-map", f"0:{v['index']}", "-map", f"0:{a['index']}",
               *(["-c:v", "copy"] if copy else ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p"]),
               *(["-c:a", "copy"] if a["codec_name"] == "aac" else ["-c:a", "aac", "-b:a", "256k"]),
               "-metadata:s:a:0", "language=jpn", "-movflags", "+faststart" if direct else "frag_keyframe+empty_moov+default_base_moof",
               "-f", "mp4", part.path if direct else "pipe:1"]
        if hashing: cmd += ["-map", f"0:{v['index']}", "-c", "copy", "-f", "streamhash", "-hash", "md5", "pipe:1" if direct else h.name]
        cmds = ([feed] if feed else []) + [argv(host, cmd)]
        if not direct: cmds.append(argv(dst.host, ["sh", "-c", 'cat > "$1"', "sh", part.path]))
        try:
            out, _ = pipeline(cmds)
            want = video_hash(out.decode() if direct else Path(h.name).read_text()) if hashing else None
            got, secs = inspect(part)
            if hashing and (not want or got != want): raise MediaError("the picture in the new MP4 differs from the source")
            if info["duration"] and abs(secs - info["duration"]) > 2: raise MediaError(f"length mismatch: {secs:.1f}s vs {info['duration']:.1f}s")
            run(dst.host, ["mv", "-n", part.path, dst.path])
        finally: run(dst.host, ["rm", "-f", part.path], ok=None)
    log(f"  wrote {dst} ({'picture identical to source, ' if hashing else ''}{secs:.0f}s)")


def video_hash(text): return next((l.split("=", 1)[1].strip() for l in text.splitlines() if ",v," in l), None)


def inspect(loc):
    """(video stream hash, length in seconds), reading the finished file back in full."""
    host, inp, feed = reader(loc)
    cmd = argv(host, [*tool(host), "-nostdin", "-v", "error", "-progress", "pipe:2", "-i", inp, "-map", "0:v:0", "-map", "0:a:0",
                      "-c", "copy", "-f", "streamhash", "-hash", "md5", "pipe:1"])
    out, err = pipeline([feed, cmd] if feed else [cmd])
    t = re.findall(r"out_time_us=(\d+)", err[-1])
    return video_hash(out.decode()), int(t[-1]) / 1e6 if t else 0.0


def put_file(data, dst, force=False):
    """Write a small file; never replaces different content unless forced. Returns what happened."""
    if test(dst, "-e"):
        old = run(dst.host, ["cat", dst.path]).stdout
        if old == data: return "unchanged"
        if not force: return "KEPT (a different file is already there; use --force-subs to replace it)"
    part = dst.parent / f".{dst.name}.part"
    subprocess.run(argv(dst.host, ["sh", "-c", 'cat > "$1"', "sh", part.path]), input=data, check=True)
    if run(dst.host, ["cat", part.path]).stdout != data: raise MediaError(f"{part} did not arrive intact")
    run(dst.host, ["mv", "-f", part.path, dst.path])
    return "written"
