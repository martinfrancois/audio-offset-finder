"""The example generator must only clean up files it owns."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize("fail_mux", [False, True])
def test_example_preserves_existing_noise_and_cleans_up(tmp_path, fail_mux):
    script = Path(__file__).resolve().parent / "examples" / "make-example.sh"
    output = tmp_path / "example folder"
    output.mkdir()
    noise = output / "noise.wav"
    noise.write_bytes(b"existing recording")
    scratch = tmp_path / "temp files"
    scratch.mkdir()
    if fail_mux:
        (output / "reference.mkv").mkdir()  # Force the first mux to fail.

    result = subprocess.run(
        [script, output], env={**os.environ, "TMPDIR": str(scratch)},
        capture_output=True, text=True, timeout=30,
    )

    assert noise.read_bytes() == b"existing recording"
    assert not list(scratch.iterdir())
    if fail_mux:
        assert result.returncode != 0
    else:
        assert result.returncode == 0, result.stderr
        assert (output / "reference.mkv").is_file()
        assert (output / "delayed.mkv").is_file()
