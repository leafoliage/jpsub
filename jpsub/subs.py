"""cues.tsv (start, end, ja, zh; meant for hand edits) and SRT output."""

def write_cues(path, cues):
    t = path.with_suffix(".part"); t.write_text("start\tend\tja\tzh\n" + "".join(f"{a:.2f}\t{b:.2f}\t{j}\t{z}\n" for a, b, j, z in cues)); t.rename(path)


def read_cues(path):
    out = []
    for n, l in enumerate(path.read_text().splitlines()[1:], 2):
        if not l.strip(): continue
        p = l.split("\t")
        try: a, b, ja, zh = float(p[0]), float(p[1]), p[2].strip(), p[3].strip(); assert len(p) == 4 and b >= a
        except (ValueError, IndexError, AssertionError): raise ValueError(f"{path}:{n}: expected start, end, Japanese, Chinese separated by tabs") from None
        out.append((a, b, ja, zh))
    return sorted(out)


def stamp(t):
    ms = round(t * 1000); return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def wrap(t, n=22):
    if "\\n" in t: return t.replace("\\n", "\n")        # a line break typed by hand in cues.tsv
    if len(t) <= n: return t
    stops = " ，。？！、…」?!"; mid = len(t) / 2
    i = min((i + 1 for i in range(len(t) - 1) if t[i] in stops and t[i + 1] not in stops), key=lambda i: abs(i - mid), default=None)
    if i is None or abs(i - mid) > len(t) * 0.3: i = int(mid + 0.5)
    return t[:i].strip() + "\n" + t[i:].strip()


def timed(cues):
    """Long enough to read, never overlapping the next cue. Timing follows the Chinese so both languages match."""
    out = []
    for c, n in zip(cues, [*cues[1:], (1e9,)]):
        a, b = c[0], c[1]
        b = min(max(b + 0.15, a + max(1.0, min(len(c[3] or c[2]) / 9, 6))), n[0] - 0.02)
        if b - a > 0.1: out.append((a, b, c[2], c[3]))
    return out


def srt(cues, lang):
    col = 2 if lang == "ja" else 3
    rows = [(c[0], c[1], c[col]) for c in timed(cues) if c[col]]
    return "".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{wrap(t)}\n\n" for i, (a, b, t) in enumerate(rows, 1))
