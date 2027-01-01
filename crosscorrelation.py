#!/usr/bin/env python3
"""
This script calculates the sync delay you should apply to file2's audio track
when muxing it into file1 (which has the video you wish to keep). Although each
file is internally in sync (audio and video), the audio streams from the two
sources may be offset relative to each other. This script extracts an audio
segment (30 minutes by default, or the whole track when it is shorter) from the
middle of the chosen audio track in each file and then uses cross-correlation
to compute the offset between them.

Usage:
    python3 crosscorrelation.py file1.mkv file2.mkv [--lang eng,fra]

Without --lang, all audio tracks are considered. With --lang, only tracks
matching one of the comma-separated language codes or its aliases are considered.
Tracks are paired by commercial name. If no names match, each file is handled
separately. You are prompted when several matching names or tracks remain.

The computed delay (in milliseconds) is the value you will supply to mkvtoolnix’s
--sync option for file2’s audio track. (A negative delay means that file2's audio
should be advanced relative to file1.)
"""

import argparse
import math
import subprocess
import json
import sys
import re

import numpy as np
from scipy.signal import correlate, correlation_lags

DEFAULT_SEG_LENGTH = 1800  # seconds
DEFAULT_SAMPLE_RATE = 48000  # Hz


def run_ffprobe(cmd):
    """Run an ffprobe command and return its stdout as text. Exit on error."""
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True
        )
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error running ffprobe: {' '.join(cmd)}\n{e.stderr}")
        sys.exit(1)


LANGUAGE_GROUPS = (
    (("eng", "en"), ("english",)),
    (("ger", "deu", "de"), ("german", "deutsch")),
    (("fra", "fre", "fr"), ("french", "francais", "français")),
    (("spa", "es"), ("spanish", "espanol", "español")),
    (("ita", "it"), ("italian", "italiano")),
    (("jpn", "ja"), ("japanese",)),
    (("zho", "chi", "zh"), ("chinese",)),
    (("kor", "ko"), ("korean",)),
    (("por", "pt"), ("portuguese", "portugues", "português")),
    (("rus", "ru"), ("russian",)),
    (("nld", "dut", "nl"), ("dutch", "nederlands")),
)

LANGUAGE_ALIASES = {
    code: set(aliases) for aliases, _ in LANGUAGE_GROUPS for code in aliases
}
LANGUAGE_PREFIXES = {
    code: list(prefixes) for aliases, prefixes in LANGUAGE_GROUPS for code in aliases
}


def normalize_language_code(lang):
    if not lang:
        return "und"
    return str(lang).strip().lower()


def language_aliases(lang):
    norm = normalize_language_code(lang)
    return LANGUAGE_ALIASES.get(norm, {norm})


def language_matches(track_lang, desired_langs):
    if not desired_langs:
        return True
    track_aliases = language_aliases(track_lang)
    for desired in desired_langs:
        if track_aliases & language_aliases(desired):
            return True
    return False


def normalize_commercial_key(name):
    if not name:
        return ""
    return re.sub(r"\s+", " ", name).strip().casefold()


def strip_language_prefix(title, language):
    if not title:
        return title
    cleaned = title.strip()
    lang = normalize_language_code(language)
    prefixes = set(language_aliases(lang))
    for alias in list(prefixes):
        prefixes.update(LANGUAGE_PREFIXES.get(alias, []))
    for prefix in sorted(prefixes, key=len, reverse=True):
        if not prefix:
            continue
        pattern = r"^" + re.escape(prefix) + r"\b[\s:-]*"
        if re.match(pattern, cleaned, flags=re.IGNORECASE):
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
            break
    return cleaned


def derive_commercial_name(title, language, codec_long_name, codec_name):
    name = title.strip() if title else ""
    if name:
        name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
        name = strip_language_prefix(name, language)
    if not name:
        name = codec_long_name or codec_name or "unknown"
    name = re.sub(r"\s+", " ", name).strip()
    return name

def get_file_duration(filename):
    """
    Returns the overall duration (in seconds) of the file using the container's metadata.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        filename
    ]
    output = run_ffprobe(cmd)
    try:
        data = json.loads(output)
        duration_str = data.get("format", {}).get("duration")
        if duration_str is None:
            raise ValueError("Duration not found in format metadata.")
        return float(duration_str)
    except (KeyError, ValueError) as e:
        print(f"Error parsing file duration from {filename}: {e}")
        sys.exit(1)


def parse_duration_tag(value):
    """Return the seconds in a Matroska DURATION tag such as 00:01:30.500000000, or None."""
    try:
        hours, minutes, seconds = str(value).split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except ValueError:
        return None


def get_track_times(filename, track):
    """
    Return start_time and end_time in seconds from the container start, which FFmpeg seeks from.

    The first packet is read because ffprobe reports no start, or 0, for a stream
    that begins after the part of the file it analyzes.
    """
    output = run_ffprobe([
        "ffprobe", "-v", "error", "-select_streams", str(track["index"]), "-read_intervals", "%+#1",
        "-show_entries", "packet=pts_time:format=start_time", "-of", "json", filename,
    ])
    data = json.loads(output)
    packets = data.get("packets") or [{}]
    start = packets[0].get("pts_time") or track.get("start_time") or 0
    container_start = float(data.get("format", {}).get("start_time") or 0)
    end = track.get("end_time")
    return {
        "start_time": float(start) - container_start,
        "end_time": None if end is None else end - container_start,
    }


def get_audio_tracks(filename):
    """
    Retrieves a list of audio streams from the given file.
    Each stream is returned as a dict with keys:
      - index           : stream index in the file
      - codec           : short codec name (e.g. aac, ac3, truehd) or None
      - codec_long_name : full codec name or None
      - language        : normalized language code or "und" if undefined
      - title           : stream title or None
      - commercial_name : display name derived from the title or codec, else "unknown"
      - commercial_key  : normalized commercial name used to match tracks
      - start_time      : stream start in seconds as a string or None
      - duration        : stream duration in seconds as a string or None
      - end_time        : DURATION tag converted to seconds or None
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index,codec_name,codec_long_name,start_time,duration:stream_tags=language,title,DURATION",
        "-of", "json",
        filename,
    ]
    output = run_ffprobe(cmd)
    try:
        data = json.loads(output)
        streams = data.get("streams", [])
        audio_streams = []
        for stream in streams:
            tags = stream.get("tags", {}) or {}
            tags = {str(k).lower(): v for k, v in tags.items()}
            language = normalize_language_code(tags.get("language"))
            title = tags.get("title")
            codec_long_name = stream.get("codec_long_name")
            commercial_name = derive_commercial_name(
                title, language, codec_long_name, stream.get("codec_name")
            )
            audio_streams.append({
                "index": stream.get("index"),
                "codec": stream.get("codec_name"),
                "codec_long_name": codec_long_name,
                "language": language,
                "title": title,
                "commercial_name": commercial_name,
                "commercial_key": normalize_commercial_key(commercial_name),
                "start_time": stream.get("start_time"),   # may be None
                "duration": stream.get("duration"),         # may be None
                "end_time": parse_duration_tag(tags.get("duration")),
            })
        return audio_streams
    except (KeyError, ValueError) as e:
        print(f"Error parsing audio streams from {filename}: {e}")
        sys.exit(1)


def filter_tracks_by_language(tracks, desired_langs):
    if not desired_langs:
        return tracks
    return [t for t in tracks if language_matches(t["language"], desired_langs)]


def describe_track(track, idx):
    title = track.get("title") or "(no title)"
    commercial = track.get("commercial_name") or "unknown"
    codec = track.get("codec") or "unknown"
    language = track.get("language") or "und"
    return f"  [{idx}] stream {track['index']} | {commercial} | {title} | {codec} | {language}"


def print_track_list(file_label, tracks):
    print(f"{file_label}:")
    for i, track in enumerate(tracks, start=1):
        print(describe_track(track, i))


def prompt_for_index(prompt, max_index):
    while True:
        try:
            choice = input(prompt).strip()
        except EOFError:
            print("No input available. Run interactively or use --lang to narrow the selection.", file=sys.stderr)
            sys.exit(1)
        try:
            idx = int(choice)
        except ValueError:
            print("Please enter a number.")
            continue
        if 1 <= idx <= max_index:
            return idx - 1
        print(f"Please choose a number between 1 and {max_index}.")


def prompt_select_track(file_label, tracks, force_prompt=False):
    if not force_prompt and len(tracks) == 1:
        track = tracks[0]
        print(f"{file_label}: using only matching track {track['index']} ({track['commercial_name']})")
        return track
    print_track_list(file_label, tracks)
    idx = prompt_for_index(f"Select audio track for {file_label} (1-{len(tracks)}): ", len(tracks))
    return tracks[idx]


def prompt_select_commercial_name(common_keys, display_names):
    print("Matching commercial names found:")
    keys = sorted(common_keys, key=lambda k: display_names.get(k, k))
    for i, key in enumerate(keys, start=1):
        print(f"  [{i}] {display_names.get(key, key)}")
    idx = prompt_for_index(f"Select commercial name (1-{len(keys)}): ", len(keys))
    return keys[idx]


def select_audio_tracks(file1_label, file2_label, tracks1, tracks2, desired_langs):
    if not tracks1:
        print(f"No audio tracks found in {file1_label}.")
        sys.exit(1)
    if not tracks2:
        print(f"No audio tracks found in {file2_label}.")
        sys.exit(1)

    filtered1 = filter_tracks_by_language(tracks1, desired_langs)
    filtered2 = filter_tracks_by_language(tracks2, desired_langs)

    if desired_langs and not filtered1:
        available = ", ".join(sorted({t["language"] for t in tracks1}))
        print(f"No audio track found in {file1_label} matching languages {desired_langs}.")
        print(f"Available languages: {available}")
        sys.exit(1)
    if desired_langs and not filtered2:
        available = ", ".join(sorted({t["language"] for t in tracks2}))
        print(f"No audio track found in {file2_label} matching languages {desired_langs}.")
        print(f"Available languages: {available}")
        sys.exit(1)

    names1 = {t["commercial_key"] for t in filtered1}
    names2 = {t["commercial_key"] for t in filtered2}
    common_keys = {k for k in names1 & names2 if k}

    if not common_keys:
        print("No matching commercial names across both files.")
        track1 = prompt_select_track(file1_label, filtered1)
        track2 = prompt_select_track(file2_label, filtered2)
        return track1, track2

    display_names = {}
    for track in filtered1 + filtered2:
        display_names.setdefault(track["commercial_key"], track["commercial_name"])

    if len(common_keys) > 1:
        selected_key = prompt_select_commercial_name(common_keys, display_names)
    else:
        selected_key = next(iter(common_keys))

    candidates1 = [t for t in filtered1 if t["commercial_key"] == selected_key]
    candidates2 = [t for t in filtered2 if t["commercial_key"] == selected_key]

    track1 = prompt_select_track(file1_label, candidates1)
    track2 = prompt_select_track(file2_label, candidates2)
    return track1, track2


def track_bounds(track_info, file_duration):
    """Return start and end in seconds, falling back to the container end."""
    start = float(track_info.get("start_time") or 0)
    duration = track_info.get("duration")
    end_tag = track_info.get("end_time")
    end = file_duration if duration is None else start + float(duration)
    # ffprobe can report the container's duration for a track that starts late.
    # FFmpeg tags the end, mkvmerge the length. Neither is past the track's end.
    if end_tag is not None and end_tag > start:
        end = min(end, end_tag)
    if end <= start:
        print("Unable to determine audio track duration.")
        sys.exit(1)
    return start, end


def compute_segment_start(track_info, file_duration, seg_length=DEFAULT_SEG_LENGTH, *, other=None):
    """Center on a single track or the time range common to two tracks."""
    start, end = track_bounds(track_info, file_duration)
    if other is None:
        # For a short single track, back up so the segment ends with the track.
        return max(0, min((start + end - seg_length) / 2, end - seg_length))

    other_start, other_end = track_bounds(*other)
    start = max(0, start, other_start)
    end = min(end, other_end)
    if end <= start:
        print("The selected audio tracks do not overlap.", file=sys.stderr)
        sys.exit(1)
    return start + max(0, end - start - seg_length) / 2


def extract_audio_segment(filename, track_index, seg_start, seg_length=DEFAULT_SEG_LENGTH,
                          sample_rate=DEFAULT_SAMPLE_RATE):
    """
    Uses ffmpeg to extract a segment of the audio track as mono 16-bit PCM.
    Parameters:
      filename    : input file name
      track_index : actual stream index of the desired audio track in the file
      seg_start   : start time (in seconds) at which to extract the segment
      seg_length  : duration (in seconds) of the segment (default DEFAULT_SEG_LENGTH)
      sample_rate : desired sample rate for extraction (default DEFAULT_SAMPLE_RATE)
    Returns:
      sample_rate, numpy array of audio samples.
    """
    cmd = [
        "ffmpeg",
        "-hide_banner", "-loglevel", "error", "-xerror",
        "-ss", f"{seg_start:.6f}",  # FFmpeg rejects exponents such as 2e-05
        "-t", str(seg_length),
        "-i", filename,
        "-map", f"0:{track_index}",
        "-ac", "1",              # mono
        "-ar", str(sample_rate), # force sample rate
        "-c:a", "pcm_s16le",
        "-f", "s16le",
        "pipe:1",
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except subprocess.CalledProcessError as e:
        detail = e.stderr.decode(errors="replace").strip()
        print(f'cannot extract audio from "{filename}": {detail}', file=sys.stderr)
        sys.exit(1)
    # Raw PCM has no length header for a non-seekable pipe to leave unfinished.
    if not result.stdout or len(result.stdout) % 2:
        print(f'cannot decode audio from "{filename}": expected complete 16-bit PCM samples', file=sys.stderr)
        sys.exit(1)
    return sample_rate, np.frombuffer(result.stdout, dtype="<i2")


def compute_audio_offset(seg1, seg2, sample_rate):
    """
    Given two 1-D numpy arrays (the audio segments from file1 and file2),
    compute the cross-correlation (using FFT convolution) and return the delay (in ms)
    that should be applied to file2’s audio so that it aligns with file1’s audio.

    The computed lag (in samples) is converted to milliseconds.
    Raises ValueError if either segment is silent (all samples have the same value).

    Note on sign: If the best correlation occurs at a positive lag (in samples),
    that means that seg2 is delayed relative to seg1. In order to align, file2's
    audio must be advanced (i.e. given a negative delay). Thus, the computed delay is:

        delay_ms = - (lag * 1000 / sample_rate)
    """
    for label, segment in (("file1", seg1), ("file2", seg2)):
        if np.min(segment) == np.max(segment):
            raise ValueError(f"The audio segment from {label} is silent. Try a longer segment or another track.")

    # Remove DC offset
    seg1 = seg1 - np.mean(seg1)
    seg2 = seg2 - np.mean(seg2)

    # Compute full cross-correlation using FFT (efficient for long signals)
    corr = correlate(seg2, seg1, mode="full", method="fft")
    lags = correlation_lags(len(seg2), len(seg1), mode="full")
    best_idx = int(np.argmax(corr))
    best_lag = lags[best_idx]
    delay_sec = - best_lag / sample_rate  # negative sign: if seg2 lags, we need to advance it
    delay_ms = delay_sec * 1000
    return delay_ms, best_lag, corr[best_idx]


def main():
    parser = argparse.ArgumentParser(
        description="Align the audio tracks of two MKV files by matching a segment from the middle."
    )
    parser.add_argument("file1", help="Primary MKV file (the video container to keep)")
    parser.add_argument("file2", help="Secondary MKV file (contains the audio track to align)")
    parser.add_argument(
        "--lang",
        help=("Comma-separated list of desired language codes (e.g. eng,fra). "
              "If provided, only audio streams with these language tags are considered."),
        default=None
    )
    parser.add_argument(
        "--seg_length",
        help="Length of the audio segment (in seconds) to use for matching (default: %(default)s)",
        type=float,
        default=DEFAULT_SEG_LENGTH,
    )
    parser.add_argument(
        "--sr",
        help="Sample rate (Hz) for audio extraction (default: %(default)s)",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
    )
    args = parser.parse_args()
    if not math.isfinite(args.seg_length) or args.seg_length <= 0:
        parser.error("--seg_length must be finite and positive")
    if args.sr <= 0:
        parser.error("--sr must be positive")
    if args.lang is not None and not any(code.strip() for code in args.lang.split(",")):
        parser.error("--lang requires at least one language code")

    desired_langs = None
    if args.lang:
        desired_langs = [normalize_language_code(lang) for lang in args.lang.split(",") if lang.strip()]

    print("Extracting audio stream info for file1 …")
    tracks1 = get_audio_tracks(args.file1)

    print("Extracting audio stream info for file2 …")
    tracks2 = get_audio_tracks(args.file2)

    track1, track2 = select_audio_tracks(args.file1, args.file2, tracks1, tracks2, desired_langs)
    print(
        "  Selected file1 audio track: "
        f"index {track1['index']}, codec {track1['codec']}, language {track1['language']}, "
        f"commercial {track1['commercial_name']}"
    )
    print(
        "  Selected file2 audio track: "
        f"index {track2['index']}, codec {track2['codec']}, language {track2['language']}, "
        f"commercial {track2['commercial_name']}"
    )

    # Get overall file durations as fallback for track durations.
    file1_duration = get_file_duration(args.file1)
    file2_duration = get_file_duration(args.file2)
    track1.update(get_track_times(args.file1, track1))
    track2.update(get_track_times(args.file2, track2))
    seg_start = compute_segment_start(
        track1, file1_duration, args.seg_length, other=(track2, file2_duration)
    )
    print(f"\nExtracting {args.seg_length:.0f} sec segments starting at {seg_start:.2f} s")

    # Extract the segments using ffmpeg
    sr1, audio1 = extract_audio_segment(args.file1, track1["index"], seg_start, args.seg_length, args.sr)
    sr2, audio2 = extract_audio_segment(args.file2, track2["index"], seg_start, args.seg_length, args.sr)
    if sr1 != sr2:
        print("Sample rates do not match. Aborting.")
        sys.exit(1)
    print(f"Extracted audio segments at {sr1} Hz with lengths: file1={len(audio1)} samples, file2={len(audio2)} samples")

    # Compute cross-correlation to find the offset between file2 and file1
    try:
        delay_ms, best_lag, max_corr = compute_audio_offset(audio1, audio2, sr1)
    except ValueError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    print("\n=== Cross-correlation results ===")
    print(f"Best lag (in samples): {best_lag}")
    print(f"Maximum correlation value: {max_corr:.2f}")
    rounded_delay_ms = round(delay_ms)
    print(f"Computed sync delay to apply to file2's audio: {rounded_delay_ms} ms")
    print("\nIn mkvtoolnix (mkvmerge), you would use:")
    print(f"    --sync <trackID>:{rounded_delay_ms}")
    print("(A negative delay means file2's audio should be advanced relative to file1.)")


if __name__ == "__main__":
    main()
