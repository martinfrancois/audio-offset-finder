#!/bin/bash
# extract_audio_from_mkv.sh
#
# Usage: ./extract_audio_from_mkv.sh <input_file> [output_prefix]
#   <input_file>    : The MKV (or other) file from which to extract audio.
#   [output_prefix] : Optional. The prefix for the output files. Default is "track_".
#
# This script uses ffprobe to count the audio streams and then loops over them,
# extracting each one as a mono PCM 16-bit WAV file.

set -euo pipefail

# Check that an input file was provided.
if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <input_file> [output_prefix]" >&2
  exit 1
fi

input_file="$1"
output_prefix="${2:-track_}"

# Count the number of audio streams in the file.
audio_streams=$(ffprobe -v error -select_streams a \
  -show_entries stream=index \
  -of csv=p=0 "$input_file")
num_tracks=$(awk 'NF { count++ } END { print count + 0 }' <<< "$audio_streams")

echo "Found $num_tracks audio stream(s) in '$input_file'."

# Video-only inputs need no extraction (or error log).
if (( num_tracks == 0 )); then
  exit 0
fi

ffmpeg_log=$(mktemp "${TMPDIR:-/tmp}/audio-offset-finder.XXXXXXXXXX")
trap 'rm -f -- "$ffmpeg_log"' EXIT

# Loop over each audio stream and extract it.
for (( i=0; i<num_tracks; i++ )); do
  # Format the output file name, e.g. track_001.wav, track_002.wav, etc.
  out=$(printf "%s%03d.wav" "$output_prefix" $((i+1)))
  echo "Extracting audio stream $i to $out..."
  # Keep stderr live (including overwrite prompts without a newline) while
  # recording it for inspection. Preserve stdout and FFmpeg's own exit status.
  statuses=(0 0)
  {
    AV_LOG_FORCE_NOCOLOR=1 ffmpeg -hide_banner -loglevel error -xerror -i "$input_file" \
      -map 0:a:$i -ac 1 -c:a pcm_s16le "$out" 2>&1 1>&3 | tee "$ffmpeg_log" >&2 ||
      statuses=("${PIPESTATUS[@]}")
  } 3>&1
  if (( statuses[0] != 0 )); then
    exit "${statuses[0]}"
  fi
  if (( statuses[1] != 0 )); then
    exit "${statuses[1]}"
  fi

  # Matroska's demuxer can report premature EOF yet exit 0, even with -xerror.
  # FFmpeg 9 prefixes the demuxer with "in#0/". The message may follow an overwrite prompt.
  if grep -Eq '(^|Overwrite\? \[y/N\] )\[(in#0/)?matroska,webm @ (0[xX])?[[:xdigit:]]+\] File ended prematurely( at pos\. [0-9]+ \(0x[[:xdigit:]]+\))?[[:space:]]*$' "$ffmpeg_log"; then
    echo "Error: '$input_file' ended prematurely; '$out' may be incomplete." >&2
    exit 1
  else
    match_status=$?
    if (( match_status != 1 )); then
      exit "$match_status"
    fi
  fi
done
