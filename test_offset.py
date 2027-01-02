import numpy as np
import pytest
from scipy.io import wavfile

import fft
from crosscorrelation import compute_audio_offset


def make_noise(sample_rate, seconds, seed=7):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.3, sample_rate * seconds)


def shift(signal, samples):
    """Delay the signal by `samples` (advance it when negative), keeping the length."""
    if samples >= 0:
        return np.concatenate([np.zeros(samples), signal])[: len(signal)]
    return np.concatenate([signal[-samples:], np.zeros(-samples)])


def to_int16(signal):
    return (signal * 32767).astype(np.int16)


def write_and_read_wav(path, sample_rate, signal):
    wavfile.write(path, sample_rate, to_int16(signal))
    rate, data = wavfile.read(path)
    return rate, data


@pytest.mark.parametrize("delay_ms", [250, -120, 0])
def test_cross_correlation_recovers_known_offset(tmp_path, delay_ms):
    sample_rate = 8000
    reference = make_noise(sample_rate, 3)
    other = shift(reference, delay_ms * sample_rate // 1000)
    rate1, seg1 = write_and_read_wav(tmp_path / "reference.wav", sample_rate, reference)
    rate2, seg2 = write_and_read_wav(tmp_path / "other.wav", sample_rate, other)
    assert rate1 == rate2 == sample_rate

    estimated_ms, best_lag, _ = compute_audio_offset(seg1, seg2, sample_rate)

    # A file whose audio arrives later must be advanced, so the sign flips.
    assert estimated_ms == pytest.approx(-delay_ms, abs=1.0)
    assert best_lag == delay_ms * sample_rate // 1000


@pytest.mark.parametrize("value", [0, 1234])
@pytest.mark.parametrize("silent_first", [True, False])
def test_cross_correlation_rejects_silent_segments(value, silent_first):
    sample_rate = 8000
    audio = to_int16(make_noise(sample_rate, 1))
    silent = np.full_like(audio, value)
    seg1, seg2 = (silent, audio) if silent_first else (audio, silent)

    with pytest.raises(ValueError, match="silent"):
        compute_audio_offset(seg1, seg2, sample_rate)


@pytest.mark.parametrize("lag, expected_ms", [(23990, -500), (5, 0), (-23990, 500)])
def test_cross_correlation_cli_rounds_sync_delay_consistently(tmp_path, monkeypatch, capsys, lag, expected_ms):
    import sys
    from crosscorrelation import main

    sample_rate = 48000
    reference = make_noise(sample_rate, 2)
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    wavfile.write(first, sample_rate, to_int16(reference))
    wavfile.write(second, sample_rate, to_int16(shift(reference, lag)))
    monkeypatch.setattr(sys, "argv", [
        "crosscorrelation.py", str(first), str(second), "--seg_length", "2", "--sr", str(sample_rate),
    ])

    main()

    lines = capsys.readouterr().out.splitlines()
    assert f"Computed sync delay to apply to file2's audio: {expected_ms} ms" in lines
    assert f"    --sync <trackID>:{expected_ms}" in lines


def test_cross_correlation_cli_stops_on_a_silent_window(tmp_path, monkeypatch, capsys):
    import sys
    from crosscorrelation import main

    source = tmp_path / "quiet-middle.wav"
    samples = to_int16(make_noise(8000, 3))
    samples[8000:16000] = 0
    wavfile.write(source, 8000, samples)
    monkeypatch.setattr(sys, "argv", [
        "crosscorrelation.py", str(source), str(source), "--seg_length", "1", "--sr", "8000",
    ])

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 1
    output = capsys.readouterr()
    assert "silent" in output.err
    assert "--sync" not in output.out


@pytest.mark.parametrize("delay_bins", [23, -10])
def test_fft_compute_delay_recovers_known_offset(delay_bins):
    sample_rate = fft.SAMPLE_RATE
    fft_bin_size = fft.DEFAULT_FFT_BIN_SIZE
    seconds = 20
    t = np.arange(sample_rate * seconds) / sample_rate
    # Noise plus two tones that switch on and off, so the spectrum changes over time.
    reference = make_noise(sample_rate, seconds)
    reference += 0.3 * np.sin(2 * np.pi * 440 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
    reference += 0.3 * np.sin(2 * np.pi * 1320 * t) * (np.sin(2 * np.pi * 0.7 * t + 1) > 0)
    other = shift(reference, delay_bins * fft_bin_size)

    estimated_seconds = fft.compute_delay(to_int16(reference), to_int16(other), sample_rate)

    # A file whose audio arrives later must be advanced, so the sign flips.
    assert estimated_seconds == pytest.approx(-delay_bins * fft_bin_size / sample_rate, abs=1e-9)


@pytest.mark.parametrize("latest_start,seek", [(0, 0), (-0.007, 0), (0.5, 1)])
def test_fft_does_not_pad_priming_or_an_already_reached_start(monkeypatch, latest_start, seek):
    import subprocess

    commands = []
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **_: commands.append(cmd))
    fft.extract_audio("input", seek, 2, "output", latest_start)
    assert len(commands) == 1
    assert "aresample=first_pts=0" not in commands[0]


@pytest.mark.parametrize("length,delay", [(1800, 0.5), (30, 0.5), (1800, 8)],
                         ids=["before-audio", "inside-audio", "after-probed-part"])
def test_container_audio_start_is_counted_once(tmp_path, monkeypatch, capsys, length, delay):
    import subprocess
    import sys
    from crosscorrelation import main

    source = tmp_path / "source.wav"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "anoisesrc=color=pink:seed=42:duration=60:sample_rate=48000", str(source),
    ], check=True, timeout=30)
    first, second = tmp_path / "ref.mkv", tmp_path / "late.mkv"
    for path, offset in [(first, "0"), (second, str(delay))]:
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=5:d=60",
            "-itsoffset", offset, "-i", str(source), "-map", "0:v", "-map", "1:a",
            "-c:v", "ffv1", "-c:a", "pcm_s16le", str(path),
        ], check=True, timeout=30)

    monkeypatch.setattr(sys, "argv", [
        "crosscorrelation.py", str(first), str(second), "--seg_length", str(length),
    ])
    main()
    assert f"--sync <trackID>:{-delay * 1000:.0f}\n" in capsys.readouterr().out
    actual = fft.align(str(first), str(second), segment_length=length)
    assert actual == pytest.approx(-delay, abs=fft.DEFAULT_FFT_BIN_SIZE / fft.SAMPLE_RATE)


def test_ffprobe_reads_audio_language_tag(tmp_path):
    import subprocess
    from crosscorrelation import get_audio_tracks

    sample = tmp_path / "language.mka"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
        "-t", "0.1", "-c:a", "pcm_s16le", "-metadata:s:a:0", "language=eng", str(sample),
    ], check=True)
    tracks = get_audio_tracks(str(sample))
    assert len(tracks) == 1
    assert tracks[0]["language"] == "eng"


@pytest.mark.parametrize("sample_rate", [8000, 16000])
def test_ffmpeg_segment_has_exact_samples_without_wav_warnings(tmp_path, sample_rate):
    import warnings
    from crosscorrelation import extract_audio_segment

    source = tmp_path / "source.wav"
    samples = to_int16(make_noise(sample_rate, 2))
    wavfile.write(source, sample_rate, samples)

    with warnings.catch_warnings():
        warnings.simplefilter("error", wavfile.WavFileWarning)
        rate, actual = extract_audio_segment(
            str(source), 0, 0.25, seg_length=1, sample_rate=sample_rate
        )

    assert rate == sample_rate
    assert len(actual) == sample_rate
    np.testing.assert_array_equal(actual, samples[sample_rate // 4:sample_rate * 5 // 4])


@pytest.mark.parametrize("malformed", [False, True], ids=["truncated", "malformed"])
@pytest.mark.parametrize("method", ["crosscorrelation", "fft"])
def test_ffmpeg_rejects_invalid_audio(tmp_path, malformed, method, capsys):
    from crosscorrelation import extract_audio_segment

    source = tmp_path / "broken.wav"
    if malformed:
        source.write_bytes(b"not a WAV file")
    else:
        wavfile.write(source, 8000, to_int16(make_noise(8000, 1)))
        source.write_bytes(source.read_bytes()[:8044])

    with pytest.raises(SystemExit) as error:
        if method == "fft":
            fft.extract_audio(str(source), 0, 1, str(tmp_path / "out.wav"))
        else:
            extract_audio_segment(str(source), 0, 0, seg_length=1, sample_rate=8000)

    assert error.value.code == 1
    output = capsys.readouterr()
    assert not output.out
    assert str(source) in output.err
    assert "ffmpeg version" not in output.err
    assert "b'" not in output.err and 'b"' not in output.err


def test_fft_alignment_keeps_equal_basenames_separate(tmp_path, monkeypatch):
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    source = to_int16(make_noise(48000, 3))
    delayed = shift(source, 5120).astype(np.int16)
    wavfile.write(first / "audio.wav", 48000, source)
    wavfile.write(second / "audio.wav", 48000, delayed)
    sentinel = tmp_path / "audio_middle.wav"
    sentinel.write_bytes(b"existing user file")
    monkeypatch.chdir(tmp_path)

    actual = fft.align(str(first / "audio.wav"), str(second / "audio.wav"))

    assert actual == pytest.approx(-5120 / 48000)
    assert sentinel.read_bytes() == b"existing user file"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["audio_middle.wav", "one", "two"]


def test_fft_extraction_failure_removes_temporary_outputs(tmp_path, monkeypatch):
    from pathlib import Path

    created = []

    def failing_extract(_input, _start, _length, output, _latest_start):
        path = Path(output)
        path.write_bytes(b"partial audio")
        created.append(path)
        raise SystemExit(1)

    monkeypatch.setattr(fft, "get_timing", lambda _path: (1, 0, 0))
    monkeypatch.setattr(fft, "extract_audio", failing_extract)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit):
        fft.align("one/audio.wav", "two/audio.wav")

    assert created
    assert not created[0].exists()
    assert not list(tmp_path.iterdir())


def test_horizontal_bins_include_each_complete_overlapping_window(monkeypatch):
    monkeypatch.setattr(fft, "fourier", lambda window: window[:2])
    assert fft.make_horiz_bins([1, 2, 3], 4, 2, 2) == {}
    assert fft.make_horiz_bins(list(range(7)), 4, 2, 2) == {
        0: [(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)]
    }


@pytest.mark.parametrize("long_first", [True, False])
def test_fft_uses_a_common_window_for_unequal_durations(tmp_path, long_first):
    source = to_int16(make_noise(48000, 20))
    long_file = str(tmp_path / "long.wav")
    short_file = str(tmp_path / "short.wav")
    wavfile.write(long_file, 48000, source)
    wavfile.write(short_file, 48000, source[:6 * 48000])
    files = (long_file, short_file) if long_first else (short_file, long_file)

    assert fft.align(*files, segment_length=4) == pytest.approx(0)


@pytest.mark.parametrize("long_first", [True, False])
def test_cross_correlation_centers_on_shared_audio(tmp_path, monkeypatch, capsys, long_first):
    import sys
    from crosscorrelation import main

    source = make_noise(8000, 20)
    long_path, short_path = tmp_path / "long.wav", tmp_path / "short.wav"
    wavfile.write(long_path, 8000, to_int16(source))
    wavfile.write(short_path, 8000, to_int16(shift(source[:5 * 8000], 800)))
    files = (long_path, short_path) if long_first else (short_path, long_path)
    monkeypatch.setattr(sys, "argv", [
        "crosscorrelation.py", *map(str, files), "--seg_length", "4", "--sr", "8000",
    ])

    main()

    output = capsys.readouterr().out
    assert "starting at 0.50 s" in output
    assert f"--sync <trackID>:{-100 if long_first else 100}" in output


def test_shared_segment_respects_track_bounds(capsys):
    from crosscorrelation import compute_segment_start

    first = {"start_time": "2", "duration": "8"}
    assert compute_segment_start(first, 20, 2, other=({"start_time": "4"}, 15)) == 6
    with pytest.raises(SystemExit, match="1"):
        compute_segment_start(first, 20, 2, other=({"start_time": "10"}, 15))
    assert "do not overlap" in capsys.readouterr().err


def run_cross_correlation(monkeypatch, capsys, *arguments):
    import sys
    from crosscorrelation import main

    monkeypatch.setattr(sys, "argv", ["crosscorrelation.py", *map(str, arguments), "--sr", "8000"])
    main()
    return int(capsys.readouterr().out.split("--sync <trackID>:")[1].split()[0])


def test_late_container_clock_does_not_hide_the_overlap(tmp_path, monkeypatch, capsys):
    import subprocess

    source, recording = tmp_path / "source.wav", tmp_path / "recording.ts"
    wavfile.write(source, 8000, to_int16(make_noise(8000, 10)))
    subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(source), "-af", "adelay=300", "-c:a", "ac3", "-ar", "48000",
        "-output_ts_offset", "2000", str(recording),
    ], check=True, timeout=30)
    assert run_cross_correlation(monkeypatch, capsys, source, recording) == pytest.approx(-300, abs=10)
    assert run_cross_correlation(monkeypatch, capsys, recording, source) == pytest.approx(300, abs=10)


@pytest.mark.parametrize("audio_start,clock_start", [(0, 0), (8, 0), (0, 20)])
def test_segment_stays_inside_audio_shorter_than_the_video(
    tmp_path, monkeypatch, capsys, audio_start, clock_start
):
    import subprocess

    source, video = tmp_path / "source.wav", tmp_path / "video.mkv"
    wavfile.write(source, 8000, to_int16(make_noise(8000, 5)))
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=5:d=60",
        "-itsoffset", str(audio_start), "-i", str(source),
        "-map", "0:v", "-map", "1:a", "-c:v", "ffv1", "-c:a", "flac",
        "-output_ts_offset", str(clock_start), str(video),
    ], check=True, timeout=30)
    assert run_cross_correlation(monkeypatch, capsys, video, video, "--seg_length", "4") == 0


def test_tiny_seek_times_are_accepted(tmp_path):
    from crosscorrelation import extract_audio_segment

    source, output = tmp_path / "source.wav", tmp_path / "output.wav"
    wavfile.write(source, 8000, to_int16(make_noise(8000, 1)))
    _, audio = extract_audio_segment(str(source), 0, 0.00002, 1, 8000)
    fft.extract_audio(str(source), 0.00002, 1, str(output))
    assert len(audio) > 0 and output.stat().st_size > 44


@pytest.mark.parametrize("clock", [0, 2000])
def test_fft_transport_stream_audio_gap(tmp_path, clock):
    import subprocess

    source, recording = tmp_path / "noise.wav", tmp_path / "late.ts"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "anoisesrc=color=pink:seed=42:duration=40:sample_rate=48000", str(source),
    ], check=True, timeout=30)
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=5:d=40",
        "-itsoffset", "0.5", "-i", str(source), "-map", "0:v", "-map", "1:a",
        "-c:v", "mpeg2video", "-c:a", "mp2", "-output_ts_offset", str(clock), str(recording),
    ], check=True, timeout=30)

    tolerance = fft.DEFAULT_FFT_BIN_SIZE / fft.SAMPLE_RATE
    for length in (fft.DEFAULT_SEGMENT_LENGTH, 30):
        delay = fft.align(str(source), str(recording), segment_length=length)
        assert delay == pytest.approx(-0.5, abs=tolerance)
        reverse = fft.align(str(recording), str(source), segment_length=length)
        assert reverse == pytest.approx(0.5, abs=tolerance)
