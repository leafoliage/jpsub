"""Speech recognition: audio -> timed Japanese lines. Finished ~10 min parts are kept, so a stopped run resumes."""
import ctypes, json, os, site
from functools import cached_property
from pathlib import Path
import numpy as np

SR = 16000
MAXC, MAXD, GAP = 30, 7.0, 0.7        # longest line in characters / seconds; pause that ends a line


class Recognizer:
    """Loads the model only when some part still needs it."""
    def __init__(self, hotwords="", model="large-v3", device="auto"):
        self.hot, self.name, self.device = hotwords or None, model, device

    @cached_property
    def model(self):
        import ctranslate2
        dev = self.device
        if dev == "auto": dev = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
        if dev == "cuda":
            for d in site.getsitepackages():
                for lib in ("cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn.so.9"):
                    if (p := Path(d, "nvidia", lib)).exists(): ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
        cache = Path(__file__).resolve().parent.parent / ".cache/hf"
        if cache.is_dir(): os.environ.setdefault("HF_HOME", str(cache))
        from faster_whisper import WhisperModel
        return WhisperModel(self.name, device=dev, compute_type="int8_float16" if dev == "cuda" else "int8")

    def __call__(self, x, off=0.0, **kw):
        # Sequential decoding on purpose: the batched mode dropped 10-25 s stretches and looped on this kind of audio.
        it, _ = self.model.transcribe(x, language="ja", beam_size=5, word_timestamps=True, condition_on_previous_text=False,
                                      **{"hotwords": self.hot, "hallucination_silence_threshold": 2.0, **kw})
        return [dict(start=s.start + off, end=s.end + off, lp=s.avg_logprob, ns=s.no_speech_prob,
                     words=[[round(w.start + off, 2), round(w.end + off, 2), w.word] for w in s.words or []]) for s in it]


def speech(x):
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    m = np.zeros(len(x) // 1600 + 20, bool)
    for v in get_speech_timestamps(x, VadOptions(threshold=0.5, min_silence_duration_ms=300, speech_pad_ms=0)):
        m[v["start"] // 1600:v["end"] // 1600] = True
    return m


def uncovered(x, spans, join, least):
    """Stretches [s] with speech but no text. spans: (start, end) already covered; join/least in 0.1 s steps."""
    cov = np.zeros(len(x) // 1600 + 20, bool)
    for a, b in spans: cov[int(a * 10):int(b * 10) + 4] = True
    miss = speech(x) & ~cov; runs = []
    for i in np.flatnonzero(miss):
        if runs and i - runs[-1][1] <= join: runs[-1][1] = i
        else: runs.append([i, i])
    return [(a / 10, b / 10) for a, b in runs if miss[a:b + 1].sum() >= least]


def repair(segs, x, rec):
    """Decode again wherever speech has no, or implausibly sparse, text."""
    words = [w for s in segs for w in s["words"]]; wins = []
    for a, b in uncovered(x, [(a, min(b, a + 0.5 * len(w.strip()) + 0.3)) for a, b, w in words], 5, 15):
        if wins and a - wins[-1][1] < 4: wins[-1][1] = b
        else: wins.append([a, b])
    for a, b in wins:
        a0 = max(max((w[1] for w in words if w[1] <= a + 0.3 and w[1] - w[0] < 2), default=0), a - 3)
        b0 = min(min((w[0] for w in words if w[0] >= b - 0.3), default=len(x) / SR), b + 3)
        new = [s for s in rec(x[int(a0 * SR):int(b0 * SR)], a0) if s["ns"] < 0.8 and s["lp"] > -1.0 and s["words"]]
        inside = lambda w: a0 - 0.05 <= w[0] < b0 - 0.05
        n = lambda ws: sum(len(w[2]) for w in ws)
        if n([w for s in new for w in s["words"]]) <= n([w for s in segs for w in s["words"] if inside(w)]): continue
        out = []
        for s in segs:
            for ws in ([w for w in s["words"] if w[0] < a0 and not inside(w)], [w for w in s["words"] if w[0] >= a0 and not inside(w)]):
                if ws: out.append({**s, "words": ws, "start": ws[0][0], "end": ws[-1][1]})
        segs = sorted(out + new, key=lambda s: s["start"])
    return segs


def cuts(x, step=600):
    """Part boundaries: the quietest 0.5 s within 20 s of each 10 min mark."""
    c, h = [0.0], SR // 4
    while len(x) / SR - c[-1] > step * 1.4:
        t = c[-1] + step; seg = x[int((t - 20) * SR):int((t + 20) * SR)]
        e = [np.square(seg[i:i + 2 * h]).mean() for i in range(0, len(seg) - 2 * h, h)]
        c.append(int((t - 20 + (int(np.argmin(e)) * h + h) / SR) * 100) / 100)
    return c + [len(x) / SR]


def split_lines(words, tok):
    """Cut a run of words into subtitle-sized lines, only at phrase starts found by the tokenizer."""
    ws = [[a, min(b, a + 0.6 * len(w.strip()) + 0.6), w.strip(), w[0].isspace()] for a, b, w in words if w.strip()]
    if not ws: return []
    ok, pos, prev = set(), 0, ""
    for k in tok.tokenize("".join(w[2] for w in ws)):
        ps = k.part_of_speech.split(",")
        if not (ps[0] in ("助詞", "助動詞", "記号") or ps[1] in ("接尾", "非自立") or prev == "接頭詞"): ok.add(pos)
        pos += len(k.surface); prev = ps[0]
    pos = 0
    for w in ws: w.append(pos in ok); pos += len(w[2])
    ln = lambda r: sum(len(w[2]) + w[3] for w in r)
    runs = [[ws[0]]]
    for p, w in zip(ws, ws[1:]):
        g = w[0] - p[1]
        if (g > GAP and w[4]) or g > 3 or (p[2][-1] in "。？！?!" and ln(runs[-1]) >= 8): runs.append([])
        runs[-1].append(w)

    def cut(r):
        if len(r) < 2 or (ln(r) <= MAXC and r[-1][1] - r[0][0] <= MAXD): return [r]
        def score(i):
            s = 4 * min(max(r[i][0] - r[i-1][1], 0), 1) - 3 * abs(ln(r[:i]) / ln(r) - 0.5) - (0 if r[i][4] else 5)
            return s + (2 if r[i-1][2][-1] in "。？！?!、," else 1.5 if r[i][3] else 0)
        i = max(range(1, len(r)), key=score)
        return cut(r[:i]) + cut(r[i:])
    return [(c[0][0], c[-1][1], "".join((" " if w[3] else "") + w[2] for w in c).strip()) for r in runs for c in cut(r)]


def transcribe(x, out, rec, log=print):
    """-> [(start, end, text)] for the whole recording. out: directory for finished parts."""
    from janome.tokenizer import Tokenizer
    out.mkdir(exist_ok=True); c = cuts(x); segs = []
    for k, (a, b) in enumerate(zip(c, c[1:]), 1):
        f = out / f"{k:02d}.json"
        if not f.exists():
            y = x[int(a * SR):int(b * SR)]
            got = repair(rec(y, vad_filter=True, vad_parameters=dict(threshold=0.35, min_silence_duration_ms=700, speech_pad_ms=300)), y, rec)
            for s in got:
                s["start"] += a; s["end"] += a; s["words"] = [[round(p + a, 2), round(q + a, 2), w] for p, q, w in s["words"]]
            t = f.with_suffix(".part"); t.write_text(json.dumps(got, ensure_ascii=False)); t.rename(f)
            log(f"  recognised part {k}/{len(c) - 1}")
        segs += json.loads(f.read_text())
    tok = Tokenizer(); lines = [l for s in segs for l in split_lines(s["words"], tok)]
    # Last pass over long gaps with a plain prompt instead of hotwords, which sometimes suppress real speech.
    extra = []
    for a, b in uncovered(x, [(a, min(b, a + 0.5 * len(t) + 1)) for a, b, t in lines], 10, 20):
        s0 = max(0, a - 1)
        for s in rec(x[int(s0 * SR):int((b + 1) * SR)], s0, hotwords=None, hallucination_silence_threshold=None,
                     initial_prompt="ラジオの公開収録です。みんなで楽しく話しています。"):
            if s["lp"] > -0.5: extra += [l for l in split_lines(s["words"], tok) if not any(p < l[1] - 0.2 and l[0] < q - 0.2 for p, q, _ in lines)]
    if extra: log(f"  recovered {len(extra)} missed lines")
    return sorted(lines + extra)
