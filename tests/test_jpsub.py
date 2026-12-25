"""Fast checks that need ffmpeg but no GPU, network or Claude."""
import subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpsub import cli, media, subs, translate as tr
from jpsub.media import Loc, MediaError

NAME = "it's 迷子　第一弾 $HOME (昼)"        # quotes, full-width space, shell characters


def make(path, *codec):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x240:d=4", "-f", "lavfi", "-i", "sine=d=4", "-pix_fmt", "yuv420p",
                    *codec, "-threads", "1", str(path)], check=True)


class Paths(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(Loc.parse("nas:/a b/c.mkv"), Loc("nas", "/a b/c.mkv"))
        self.assertEqual(Loc.parse("me@nas.lan:/a/c.mkv").host, "me@nas.lan")
        self.assertIsNone(Loc.parse("/a/c.mkv").host)
        with self.assertRaises(MediaError): Loc.parse("nas:relative.mkv")

    def test_quote(self):
        self.assertEqual(subprocess.run(["sh", "-c", "printf %s " + media.quote(NAME)], capture_output=True, text=True).stdout, NAME)
        with self.assertRaises(MediaError): media.quote("a\\b")


class Files(unittest.TestCase):
    """'fake' is an SSH host whose commands run through a local shell, so remote code paths are really executed."""
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); self.d = Path(self.t.name); self.addCleanup(self.t.cleanup)
        ssh = self.d / "ssh"; ssh.write_text('#!/bin/sh\nshift\nexec sh -c "$1"\n'); ssh.chmod(0o755)
        p = mock.patch.object(media, "SSH", [str(ssh)]); p.start(); self.addCleanup(p.stop)
        self.addCleanup(lambda: media.remote_ffmpeg.__setitem__(slice(None), ["ffmpeg"])); media.ffmpeg_works.cache_clear()

    def convert(self, src_host, dst_host, remote="ffmpeg", codec=("-c:v", "libx264", "-c:a", "pcm_s16le")):
        media.remote_ffmpeg[:] = [remote]
        a, b = self.d / "in", self.d / "out"; a.mkdir(); b.mkdir(); make(a / f"{NAME}.mkv", *codec)
        src = media.expand(Loc(src_host, str(a)))[0]; info = media.probe(src); dst = Loc(dst_host, str(b)) / f"{src.stem}.mp4"
        media.convert(src, info, dst, lambda *_: None)
        r = media.probe(Loc(None, dst.path)); self.assertEqual((r["video"]["codec_name"], r["audio"]["codec_name"]), ("h264", "aac"))
        self.assertEqual([f.name for f in b.iterdir()], [f"{NAME}.mp4"])
        media.extract_audio(src, info, self.d / "a.flac"); self.assertAlmostEqual(len(media.load_audio(self.d / "a.flac")) / 16000, 4, delta=0.2)

    def test_local(self): self.convert(None, None)
    def test_same_host(self): self.convert("fake", "fake")
    def test_remote_without_ffmpeg(self): self.convert("fake", "fake", "/nonexistent/ffmpeg")
    def test_remote_to_local(self): self.convert("fake", None)
    def test_local_to_remote(self): self.convert(None, "fake")
    def test_reencode(self): self.convert(None, None, codec=("-c:v", "mpeg4", "-c:a", "aac"))

    def test_unplayable_mp4_is_not_overwritten(self):
        f = self.d / "a.mp4"; make(f, "-c:v", "libx264", "-c:a", "ac3"); before = f.read_bytes(); out = []
        with mock.patch("jpsub.cli.log", lambda *a: out.append(" ".join(map(str, a)))):
            self.assertFalse(cli.main([str(f), "--steps", "mp4", "--work", str(self.d / "w")]))
        self.assertIn("NOT converted", "\n".join(out)); self.assertEqual(f.read_bytes(), before)

    def test_existing_files_are_kept(self):
        d = Loc("fake", str(self.d)) / f"{NAME}.srt"
        self.assertEqual(media.put_file(b"1", d), "written"); self.assertEqual(media.put_file(b"1", d), "unchanged")
        self.assertIn("KEPT", media.put_file(b"2", d)); self.assertEqual(Path(d.path).read_bytes(), b"1")
        self.assertEqual(media.put_file(b"2", d, True), "written"); self.assertEqual(Path(d.path).read_bytes(), b"2")

    def test_folder_prefers_original(self):
        for n in ("a.mkv", "a.mp4", "b.mp4", ".c.mp4", "a.ja.srt"): (self.d / n).touch()
        self.assertEqual([v.name for v in media.expand(Loc("fake", str(self.d)))], ["a.mkv", "b.mp4"])


class Text(unittest.TestCase):
    def test_answer_check(self):
        c = lambda a, b, ja="あ", zh="啊": dict(first=a, last=b, ja=ja, zh=zh)
        self.assertIsNone(tr.problems([c(1, 1), c(2, 3), c(4, 4, "", "")], 1, 4))
        for bad in ([c(1, 1), c(3, 4)], [c(1, 3)], [c(1, 4, "あ", "")], [c(1, 4, "あ", "ありがとう")]): self.assertTrue(tr.problems(bad, 1, 4))

    def test_chunks_retry_and_resume(self):
        lines = [(i, i + 0.5, f"行{i}") for i in range(150)]; calls = []
        def ask(system, prompt, *_):
            body = prompt.split("<lines>\n")[1].split("\n</lines>")[0].splitlines(); calls.append(1)
            if len(calls) == 1: body = body[:-1]                    # first answer loses a line
            return [dict(first=int(l.split("|")[0]), last=int(l.split("|")[0]), ja=l.split("|")[1], zh="行") for l in body], None
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tr, "ask", ask):
            r = tr.translate(lines, Path(d) / "t", {}, jobs=1, log=lambda *_: None); self.assertEqual((len(r), len(calls)), (150, 3))
            self.assertEqual([x[2] for x in r], [l[2] for l in lines])
            tr.translate(lines, Path(d) / "t", {}, jobs=1, log=lambda *_: None); self.assertEqual(len(calls), 3)

    def test_silence_inside_merged_cue(self): self.assertEqual(tr.span([(0, 1, "あ"), (30, 31, "ありがとう")]), (30, 31))

    def test_wrap(self): self.assertEqual(subs.wrap("來了～\\n迷子中心"), "來了～\n迷子中心")

    def test_srt(self):
        cues = [(0, 0.2, "はい", "好"), (0.5, 2, "長い" * 15, "很長" * 15), (3661.5, 3662, "あ", "啊")]
        for lang in ("ja", "zh-TW"):
            s = subs.srt(cues, lang); self.assertIn("00:00:00,000 --> 00:00:00,480", s); self.assertIn("01:01:01,500 -->", s)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "cues.tsv"; subs.write_cues(f, cues); self.assertEqual(subs.read_cues(f), cues)
            f.write_text("h\n1 2 x\n")
            with self.assertRaises(ValueError): subs.read_cues(f)


if __name__ == "__main__": unittest.main()
