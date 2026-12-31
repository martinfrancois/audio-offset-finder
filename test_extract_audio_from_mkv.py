"""Regression tests for the standalone audio extraction script."""

import os
from pathlib import Path
import subprocess
import wave

import pytest


SCRIPT = Path(__file__).resolve().with_name("extract_audio_from_mkv.sh")


def extract(tmp_path, *args):
    return subprocess.run(
        [str(SCRIPT), *map(str, args)], cwd=tmp_path, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=30,
    )


def ffmpeg(*args):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *map(str, args)],
        check=True, timeout=30,
    )


def test_usage_is_an_error_on_stderr(tmp_path):
    result = extract(tmp_path)
    assert result.returncode == 1
    assert not result.stdout
    assert "Usage:" in result.stderr


@pytest.mark.parametrize("exists", [False, True], ids=["missing", "corrupt"])
def test_invalid_input_fails_before_extracting(tmp_path, exists):
    source = tmp_path / "invalid.mkv"
    if exists:
        source.write_bytes(b"not a Matroska file")
    result = extract(tmp_path, source)
    assert result.returncode != 0
    assert result.stderr
    assert "Found 0 audio stream(s)" not in result.stdout
    assert not list(tmp_path.glob("*.wav"))


def test_video_only_is_a_successful_noop(tmp_path):
    source = tmp_path / "video.mkv"
    ffmpeg("-f", "lavfi", "-i", "color=s=64x64:r=5:d=1", "-c:v", "ffv1", "-an", source)
    result = extract(tmp_path, source)
    assert result.returncode == 0, result.stderr
    assert "Found 0 audio stream(s)" in result.stdout
    assert not list(tmp_path.glob("*.wav"))


@pytest.mark.parametrize("prefix", [None, "with space_"])
def test_extracts_both_tracks_in_order(tmp_path, prefix):
    source = tmp_path / "two tracks.mkv"
    ffmpeg(
        "-f", "lavfi", "-i", "color=s=64x64:r=5:d=1",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=700:sample_rate=8000:duration=1",
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "ffv1", "-c:a", "pcm_s16le", source,
    )
    result = extract(tmp_path, source, *(() if prefix is None else (prefix,)))
    assert result.returncode == 0, result.stderr
    assert "Found 2 audio stream(s)" in result.stdout
    names = [f"{prefix or 'track_'}001.wav", f"{prefix or 'track_'}002.wav"]
    assert sorted(p.name for p in tmp_path.glob("*.wav")) == names
    for name, frequency in zip(names, (440, 700)):
        with wave.open(str(tmp_path / name), "rb") as audio:
            assert (audio.getnchannels(), audio.getsampwidth()) == (1, 2)
            assert audio.getnframes() == audio.getframerate() == 8000
            samples = audio.readframes(audio.getnframes())
        values = [int.from_bytes(samples[i:i+2], "little", signed=True)
                  for i in range(0, len(samples), 2)]
        crossings = sum(a <= 0 < b for a, b in zip(values, values[1:]))
        assert crossings == pytest.approx(frequency, abs=1)


def test_truncated_audio_fails_extraction(tmp_path):
    source = tmp_path / "truncated.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * 8000)
    source.write_bytes(source.read_bytes()[:8045])
    # A valid header permits probing; decoding, rather than probing, must fail.
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(source)],
        capture_output=True, text=True, timeout=30,
    )
    assert probe.returncode == 0 and probe.stdout.strip() == "0"
    result = extract(tmp_path, source)
    assert result.returncode != 0
    assert "Extracting audio stream 0" in result.stdout
    assert result.stderr


def write_stub(tmp_path, monkeypatch, name, body):
    binary = tmp_path / name
    binary.write_text("#!/bin/bash\n" + body)
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])


def test_partial_probe_failure_is_not_masked(tmp_path, monkeypatch):
    write_stub(tmp_path, monkeypatch, "ffprobe", "printf '0\\n1\\n'; exit 23\n")
    write_stub(tmp_path, monkeypatch, "ffmpeg", "touch called; exit 0\n")
    result = extract(tmp_path, "input.mkv")
    assert result.returncode == 23
    assert not result.stdout
    assert not (tmp_path / "called").exists()


def test_first_encoder_failure_prevents_later_success(tmp_path, monkeypatch):
    write_stub(tmp_path, monkeypatch, "ffprobe", "printf '0\\n1\\n'\n")
    write_stub(tmp_path, monkeypatch, "ffmpeg", """
printf '%s\\n' "$@" >> calls
if [ -f called ]; then exit 0; fi
touch called
exit 37
""")
    result = extract(tmp_path, "input.mkv")
    assert result.returncode == 37
    assert "Extracting audio stream 1" not in result.stdout
    args = (tmp_path / "calls").read_text().splitlines()
    assert args[:4] == ["-hide_banner", "-loglevel", "error", "-xerror"]
    assert args.count("-xerror") == 1
    assert "0:a:0" in args and "0:a:1" not in args
