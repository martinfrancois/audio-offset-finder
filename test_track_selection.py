import json

import pytest

import crosscorrelation


def test_language_aliases_and_titles_pair_the_matching_audio_tracks(monkeypatch):
    streams = {
        "reference.mkv": [
            {"index": 1, "codec_name": "dts", "tags": {"LANGUAGE": "deu", "TITLE": "German DTS-HD (5.1)"}},
            {"index": 2, "codec_name": "aac", "tags": {"language": "eng", "title": "English AAC"}},
        ],
        "other.mkv": [
            {"index": 4, "codec_name": "aac", "tags": {"language": "eng", "title": "English AAC"}},
            {"index": 5, "codec_name": "dts", "tags": {"language": "ger", "title": "Deutsch DTS-HD (5.1)"}},
        ],
    }
    monkeypatch.setattr(
        crosscorrelation, "run_ffprobe", lambda command: json.dumps({"streams": streams[command[-1]]})
    )
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("An unambiguous pair must not prompt"))

    first, second = crosscorrelation.select_audio_tracks(
        "reference.mkv", "other.mkv",
        crosscorrelation.get_audio_tracks("reference.mkv"),
        crosscorrelation.get_audio_tracks("other.mkv"),
        ["de"],
    )

    assert (first["index"], second["index"]) == (1, 5)
    assert first["commercial_key"] == second["commercial_key"] == "dts-hd"


@pytest.mark.parametrize("native,english,lang1,lang2,desired,codec,key", [
    ("Français DTS-HD (5.1)", "French DTS-HD (5.1)", "fra", "fre", "fr", "dts", "dts-hd"),
    ("FRANCAIS: DTS-HD", "French DTS-HD", "fr", "fra", "fre", "dts", "dts-hd"),
    ("Español AC3", "Spanish AC3", "spa", "es", "es", "ac3", "ac3"),
    ("Espanol - AC3", "Spanish AC3", "es", "spa", "spa", "ac3", "ac3"),
    ("Português AAC", "Portuguese AAC", "por", "pt", "pt", "aac", "aac"),
    ("Portugues AAC", "Portuguese AAC", "pt", "por", "por", "aac", "aac"),
    ("Nederlands FLAC", "Dutch FLAC", "nld", "dut", "nl", "flac", "flac"),
])
def test_native_language_names_pair_without_prompt(
    monkeypatch, native, english, lang1, lang2, desired, codec, key
):
    def stream(index, language, title, codec_name):
        return {
            "index": index, "codec_name": codec_name,
            "tags": {"language": language, "title": title},
        }

    streams = {
        "reference.mkv": [
            stream(1, lang1, native, codec),
            stream(2, lang1, "Opus", "opus"),
            stream(3, "eng", "English TrueHD", "truehd"),
        ],
        "other.mkv": [
            stream(4, lang2, "MP3", "mp3"),
            stream(5, lang2, english, codec),
            stream(6, "eng", "English TrueHD", "truehd"),
        ],
    }
    monkeypatch.setattr(
        crosscorrelation, "run_ffprobe", lambda command: json.dumps({"streams": streams[command[-1]]})
    )
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("An unambiguous pair must not prompt"))

    first, second = crosscorrelation.select_audio_tracks(
        "reference.mkv", "other.mkv",
        crosscorrelation.get_audio_tracks("reference.mkv"),
        crosscorrelation.get_audio_tracks("other.mkv"),
        [desired],
    )

    assert (first["index"], second["index"]) == (1, 5)
    assert first["commercial_key"] == second["commercial_key"] == key


@pytest.mark.parametrize("title,language,expected", [
    ("Français DTS-HD", "eng", "Français DTS-HD"),
    ("Españolito AC3", "spa", "Españolito AC3"),
    ("AAC Português", "por", "AAC Português"),
    ("Nederlands FLAC", "eng", "Nederlands FLAC"),
    ("Original DTS-HD", "fra", "Original DTS-HD"),
])
def test_language_prefix_does_not_strip_unrelated_title_text(title, language, expected):
    assert crosscorrelation.derive_commercial_name(title, language, None, "dts") == expected


def track(index, codec):
    return {
        "index": index, "codec": codec, "language": "eng", "title": codec,
        "commercial_name": codec, "commercial_key": codec.casefold(),
    }


@pytest.mark.parametrize("empty", ["first.mkv", "second.mkv"])
def test_no_audio_tracks_reports_the_empty_file(empty, capsys):
    first = [] if empty == "first.mkv" else [track(1, "AAC")]
    second = [] if empty == "second.mkv" else [track(2, "AAC")]
    with pytest.raises(SystemExit) as error:
        crosscorrelation.select_audio_tracks("first.mkv", "second.mkv", first, second, [])

    assert error.value.code == 1
    assert f"No audio tracks found in {empty}" in capsys.readouterr().out


def test_distinct_single_tracks_are_selected_without_prompting(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Unexpected prompt"))
    first, second = track(1, "AAC"), track(4, "DTS")
    assert crosscorrelation.select_audio_tracks(
        "a.mkv", "b.mkv", [first], [second], []
    ) == (first, second)


def test_disjoint_groups_prompt_for_each_file(monkeypatch):
    choices = iter(["2", "2"])
    monkeypatch.setattr("builtins.input", lambda _: next(choices))
    first, second = crosscorrelation.select_audio_tracks(
        "a.mkv", "b.mkv", [track(1, "AAC"), track(3, "DTS")],
        [track(5, "FLAC"), track(7, "Opus")], [],
    )
    assert (first["index"], second["index"]) == (3, 7)


def test_duplicate_names_prompt_only_within_the_matching_group(monkeypatch):
    choices = iter(["2"])
    monkeypatch.setattr("builtins.input", lambda _: next(choices))
    first, second = crosscorrelation.select_audio_tracks(
        "a.mkv", "b.mkv", [track(1, "AAC"), track(2, "DTS"), track(3, "DTS")],
        [track(5, "DTS")], [],
    )
    assert (first["index"], second["index"]) == (3, 5)


@pytest.mark.parametrize("title,long_name,codec,expected", [
    ("Dolby Digital (5.1)", "Dolby AC-3", "ac3", "Dolby Digital"),
    ("  ", "Dolby AC-3", "ac3", "Dolby AC-3"),
    (None, None, "ac3", "ac3"),
    (None, None, None, "unknown"),
])
def test_commercial_name_fallbacks(title, long_name, codec, expected):
    assert crosscorrelation.derive_commercial_name(title, "eng", long_name, codec) == expected


def test_prompt_retries_invalid_choices(monkeypatch, capsys):
    choices = iter(["bad", "0", "3", "2"])
    monkeypatch.setattr("builtins.input", lambda _: next(choices))
    assert crosscorrelation.prompt_for_index("Choose: ", 2) == 1
    output = capsys.readouterr().out
    assert "Please enter a number" in output
    assert output.count("between 1 and 2") == 2


def test_ambiguous_codec_groups_use_one_selection_for_both_files(monkeypatch):
    prompts = []

    def choose(prompt):
        prompts.append(prompt)
        return "2"

    monkeypatch.setattr("builtins.input", choose)

    first, second = crosscorrelation.select_audio_tracks(
        "reference.mkv", "other.mkv",
        [track(1, "AAC"), track(2, "DTS")],
        [track(4, "DTS"), track(5, "AAC")],
        ["en"],
    )

    assert (first["index"], second["index"]) == (2, 4)
    assert len(prompts) == 1


def test_missing_requested_language_stops_before_prompting(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Missing language must not prompt"))
    tracks = [{"index": 1, "codec": "aac", "language": "eng"}]

    with pytest.raises(SystemExit) as error:
        crosscorrelation.select_audio_tracks("reference.mkv", "other.mkv", tracks, tracks, ["de"])

    assert error.value.code == 1
    assert "Available languages: eng" in capsys.readouterr().out


@pytest.mark.parametrize("flag, value", [
    ("--seg_length", "0"), ("--seg_length", "-1"), ("--seg_length", "nan"),
    ("--seg_length", "inf"), ("--sr", "0"), ("--sr", "-1"),
    ("--lang", ""), ("--lang", " , , "),
])
def test_invalid_arguments_fail_before_probing(monkeypatch, capsys, flag, value):
    monkeypatch.setattr("sys.argv", ["crosscorrelation.py", "a.mkv", "b.mkv", flag, value])
    monkeypatch.setattr(crosscorrelation, "get_audio_tracks", lambda *_: pytest.fail("probed file"))
    with pytest.raises(SystemExit) as error:
        crosscorrelation.main()
    assert error.value.code == 2
    assert flag in capsys.readouterr().err


def test_no_input_at_track_prompt(monkeypatch, capsys):
    def closed_input(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed_input)
    with pytest.raises(SystemExit) as exc:
        crosscorrelation.prompt_for_index("Choose: ", 2)
    assert exc.value.code == 1
    assert "--lang" in capsys.readouterr().err


@pytest.mark.parametrize("start,duration,length,expected", [
    (0, 80, 20, 30),
    (10, 80, 20, 40),
    (-10, 80, 20, 20),
    (-40, 80, 20, 0),
    (10, None, 20, 45),
    (0, 20, 20, 0),
    (0, 10, 20, 0),
    (15, 10, 20, 5),
])
def test_segment_start(start, duration, length, expected):
    track = {"start_time": start, "duration": duration}
    assert crosscorrelation.compute_segment_start(track, 100, length) == expected


@pytest.mark.parametrize("duration", [0, -1, None])
def test_invalid_effective_duration(duration):
    track = {"start_time": 100, "duration": duration}
    with pytest.raises(SystemExit) as error:
        crosscorrelation.compute_segment_start(track, 100, 10)
    assert error.value.code == 1


def test_language_aliases_and_prefixes_are_consistent():
    aliases = crosscorrelation.LANGUAGE_ALIASES
    prefixes = crosscorrelation.LANGUAGE_PREFIXES
    assert aliases.keys() == prefixes.keys()
    for code, group in aliases.items():
        assert code in group
        for alias in group:
            assert crosscorrelation.language_aliases(alias) == group
            assert prefixes[alias] == prefixes[code]
