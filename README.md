# jpsub

Turns Japanese videos into Traditional Chinese (`zh-TW`) and Japanese subtitles, plus an MP4 that browsers can play. Videos can be on this machine or on another one reached over SSH. Remote videos are never saved here; only a small mono audio file is.

## Setup

    uv sync --extra cuda      # leave out "--extra cuda" on a machine without an NVIDIA GPU (much slower)
    claude                    # sign in once; translation uses this command and counts towards that account's usage

`ffmpeg` is needed on this machine. The speech model (about 3 GB) downloads on first use. To keep it in this folder, run `mkdir -p .cache/hf` first.

## Use

    uv run jpsub nas:/data/videos/show.mkv --profile mygo             # one remote video, results beside it
    uv run jpsub nas:/data/videos --profile mygo                      # every video directly in that folder
    uv run jpsub ~/Videos/show.mkv --dest nas:/data/jellyfin/videos   # local video, results on the server
    uv run jpsub nas:/data/videos --dry-run                           # check access, change nothing

Remote paths are `host:/absolute/path`, where `host` is anything `ssh host` accepts without a password prompt. Rerunning continues where it stopped. Existing videos are never replaced, and different subtitles only with `--force-subs`. Originals are never deleted.

| Step | Result in `work/<video name>/` |
|---|---|
| `audio` | `audio.flac`, can be deleted later |
| `asr` | `lines.json`, recognised with faster-whisper large-v3 |
| `translate` | `cues.tsv`: start, end, corrected Japanese, Chinese |
| `srt` | `<video>.zh-TW.srt`, `<video>.ja.srt` |
| `mp4` | written straight to the destination; skipped if browsers can already play the file |
| `install` | copies the subtitles to the destination |

**Fix a line:** edit `work/<video>/cues.tsv` (`\n` forces a line break), then

    uv run jpsub nas:/data/videos/show.mkv --steps srt,install --force-subs

**Translate again**, for example after changing the profile: delete `cues.tsv` and run without `--steps`.

**Another show:** copy `profiles/mygo.toml` and change the names, glossary and style. Without `--profile` it still works, but names will be less accurate.

## MP4 conversion

H.264 video is copied unchanged and checked against the source; anything else is re-encoded to H.264. Audio becomes AAC. When source and destination are on one host with a working ffmpeg, the work happens there. Otherwise the video streams through this machine, which uses the network twice and gives a fragmented MP4 that some players seek in more slowly.

If ffmpeg on the server needs a special command, pass it. For FreeBSD 15.0 with a package built for 15.1:

    --remote-ffmpeg "env LD_LIBRARY_PATH=/path/to/15.1/lib /usr/local/bin/ffmpeg"

## Jellyfin

Scan the library after new files arrive. If a proxy such as Cloudflare caches `.js`, a newly added language can show the old text for a few hours; sign out and in again, or exclude `/Subtitles/` from its cache.

## Tests

    uv run python -m unittest discover tests     # needs ffmpeg; no GPU, network or Claude
