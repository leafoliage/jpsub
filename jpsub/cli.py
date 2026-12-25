"""jpsub: subtitles and MP4 for Japanese videos on this machine or behind SSH."""
import argparse, json, shlex, sys, tomllib
from pathlib import Path
from . import media, subs
from .media import Loc, MediaError

STEPS = ["audio", "asr", "translate", "srt", "mp4", "install"]
LANGS = ["zh-TW", "ja"]


def log(*a): print(*a, flush=True)


def load_profile(name):
    if not name: return {}
    p = Path(name)
    if not p.is_file(): p = Path(__file__).resolve().parent.parent / "profiles" / f"{name}.toml"
    if not p.is_file(): raise MediaError(f"no profile {name}")
    return tomllib.loads(p.read_text())


def process(src, o, prof, rec):
    log(f"\n== {src}")
    work = Path(o.work).resolve() / src.stem; dest = o.dest or src.parent
    audio, lines_f, cues_f, meta = work / "audio.flac", work / "lines.json", work / "cues.tsv", work / "source.json"
    info = media.probe(src); v = info["video"]
    log(f"  {info['duration']:.0f}s, video {v and v['codec_name']}, audio {info['audio']['codec_name']}, ffmpeg on source host: {'yes' if media.ffmpeg_works(src.host) else 'no'}")
    if o.dry_run: log(f"  would run {', '.join(o.steps)}; output to {dest}"); return
    work.mkdir(parents=True, exist_ok=True)
    if meta.exists() and (old := json.loads(meta.read_text()))["duration"] and abs(old["duration"] - info["duration"]) > 2:
        raise MediaError(f"{work} belongs to a different video ({old['source']}); use another --work folder")
    if not meta.exists(): meta.write_text(json.dumps({"source": str(src), "duration": info["duration"]}, ensure_ascii=False))
    need = {"cues": cues_f.exists(), "lines": lines_f.exists()}
    if "audio" in o.steps and not audio.exists() and not need["lines"] and not need["cues"]:
        log("  extracting audio"); media.extract_audio(src, info, audio)
    if "asr" in o.steps and not need["lines"] and not need["cues"]:
        if not audio.exists(): raise MediaError("no audio yet: run the audio step first")
        x = media.load_audio(audio)
        if info["duration"] and abs(len(x) / 16000 - info["duration"]) > 5:
            audio.unlink(); raise MediaError(f"audio is {len(x) / 16000:.0f}s but the video is {info['duration']:.0f}s; removed it, run again")
        from .asr import transcribe
        lines = transcribe(x, work / "parts", rec, log)
        lines_f.write_text(json.dumps(lines, ensure_ascii=False)); log(f"  {len(lines)} lines recognised")
    if "translate" in o.steps and not cues_f.exists():
        if not lines_f.exists(): raise MediaError("no transcript yet: run the asr step first")
        from .translate import translate
        cues = translate(json.loads(lines_f.read_text()), work / "translated", prof, o.model, o.effort, o.jobs, log)
        subs.write_cues(cues_f, cues); log(f"  {len(cues)} cues in {cues_f}")
    files = {l: work / f"{src.stem}.{l}.srt" for l in o.langs}
    if "srt" in o.steps:
        if not cues_f.exists(): raise MediaError("no translation yet: run the translate step first")
        cues = subs.read_cues(cues_f)
        for l, f in files.items(): f.write_text(subs.srt(cues, l))
    if "mp4" in o.steps:
        if media.playable(src, info): log("  already plays in browsers, no conversion needed")
        elif str(dest / f"{src.stem}.mp4") == str(src):
            log("  NOT converted: browsers cannot play this MP4, but the new one would have the same name; choose another folder with --dest")
        else: media.convert(src, info, dest / f"{src.stem}.mp4", log)
    if "install" in o.steps:
        for l, f in files.items():
            if not f.exists(): raise MediaError("no subtitles yet: run the srt step first")
            d = dest / f.name; log(f"  {d}: {media.put_file(f.read_bytes(), d, o.force_subs)}")


def main(args=None):
    def listed(allowed):
        def f(s):
            got = [x for x in s.split(",") if x]
            if not got or (bad := [x for x in got if x not in allowed]): raise argparse.ArgumentTypeError(f"choose from {', '.join(allowed)}")
            return got
        return f
    p = argparse.ArgumentParser(prog="jpsub", description=__doc__)
    p.add_argument("source", nargs="+", help="video or folder: /path/on/this/machine or host:/path/over/ssh")
    p.add_argument("--dest", help="where the MP4 and subtitles go, local or host:/dir (default: beside each video)")
    p.add_argument("--profile", help="names, glossary and style: a name in profiles/ or a .toml path")
    p.add_argument("--steps", type=listed(STEPS), default=STEPS, help=f"comma list, default all: {','.join(STEPS)}")
    p.add_argument("--langs", type=listed(LANGS), default=LANGS, help="default zh-TW,ja")
    p.add_argument("--work", default="work", help="folder for audio, transcripts and editable cues.tsv (default: work)")
    p.add_argument("--remote-ffmpeg", default="ffmpeg", help='ffmpeg command on the SSH host, e.g. "env LD_LIBRARY_PATH=/x/lib ffmpeg"')
    p.add_argument("--asr-model", default="large-v3"); p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--model", default="opus", help="Claude model for translation (default: opus)")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--jobs", type=int, default=3, help="translation requests at the same time (default: 3)")
    p.add_argument("--force-subs", action="store_true", help="replace subtitle files that differ at the destination")
    p.add_argument("--dry-run", action="store_true", help="only check access and show what would happen")
    o = p.parse_args(args)
    media.remote_ffmpeg[:] = shlex.split(o.remote_ffmpeg)
    try:
        prof = load_profile(o.profile); o.dest = Loc.parse(o.dest) if o.dest else None
        if o.dest and not media.test(o.dest, "-d"): raise MediaError(f"destination folder not found: {o.dest}")
        videos = [v for s in o.source for v in media.expand(Loc.parse(s))]
    except (MediaError, tomllib.TOMLDecodeError) as e: log(f"error: {e}"); return 2
    if not videos: log("no videos found"); return 2
    if len({v.stem for v in videos}) < len(videos): log("error: two videos share a name; run them separately with different --work folders"); return 2
    from .asr import Recognizer
    rec = Recognizer(prof.get("hotwords", ""), o.asr_model, o.device); failed = []
    for v in videos:
        try: process(v, o, prof, rec)
        except (RuntimeError, ValueError, OSError) as e: log(f"  FAILED: {e}"); failed.append(str(v))
    log(f"\n{len(videos) - len(failed)} of {len(videos)} finished"); [log("  failed:", f) for f in failed]
    return bool(failed)
