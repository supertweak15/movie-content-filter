from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class VideoStream:
    index: int
    codec: str | None
    profile: str | None
    width: int | None
    height: int | None
    pixel_format: str | None
    frame_rate: str | None
    frames: int | None


@dataclass
class AudioStream:
    index: int
    codec: str | None
    sample_rate: int | None
    channels: int | None
    channel_layout: str | None
    language: str | None


@dataclass
class SubtitleStream:
    index: int
    codec: str | None
    language: str | None
    title: str | None


@dataclass
class Chapter:
    start_seconds: float
    end_seconds: float
    title: str | None


@dataclass
class MovieInfo:
    path: str
    filename: str
    size_bytes: int
    format_name: str | None
    duration_seconds: float | None
    bitrate: int | None
    video_streams: list[VideoStream]
    audio_streams: list[AudioStream]
    subtitle_streams: list[SubtitleStream]
    chapters: list[Chapter]


def _integer(value) -> int | None:
    if value in (None, "", "N/A"):
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value) -> float | None:
    if value in (None, "", "N/A"):
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def probe_movie(movie_path: str | Path) -> MovieInfo:
    path = Path(movie_path)

    if not path.is_file():
        raise FileNotFoundError(f"Movie not found: {path}")

    ffprobe = shutil.which("ffprobe")

    if ffprobe is None:
        raise RuntimeError("ffprobe is not available on PATH.")

    command = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        str(path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    data = json.loads(result.stdout)

    videos: list[VideoStream] = []
    audios: list[AudioStream] = []
    subtitles: list[SubtitleStream] = []

    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type")
        tags = stream.get("tags", {})

        if codec_type == "video":
            videos.append(
                VideoStream(
                    index=stream["index"],
                    codec=stream.get("codec_name"),
                    profile=stream.get("profile"),
                    width=_integer(stream.get("width")),
                    height=_integer(stream.get("height")),
                    pixel_format=stream.get("pix_fmt"),
                    frame_rate=stream.get("avg_frame_rate"),
                    frames=_integer(
                        stream.get("nb_frames")
                        or tags.get("NUMBER_OF_FRAMES")
                    ),
                )
            )

        elif codec_type == "audio":
            audios.append(
                AudioStream(
                    index=stream["index"],
                    codec=stream.get("codec_name"),
                    sample_rate=_integer(stream.get("sample_rate")),
                    channels=_integer(stream.get("channels")),
                    channel_layout=stream.get("channel_layout"),
                    language=tags.get("language"),
                )
            )

        elif codec_type == "subtitle":
            subtitles.append(
                SubtitleStream(
                    index=stream["index"],
                    codec=stream.get("codec_name"),
                    language=tags.get("language"),
                    title=tags.get("title"),
                )
            )

    chapters = [
        Chapter(
            start_seconds=_float(chapter.get("start_time")) or 0.0,
            end_seconds=_float(chapter.get("end_time")) or 0.0,
            title=chapter.get("tags", {}).get("title"),
        )
        for chapter in data.get("chapters", [])
    ]

    format_data = data.get("format", {})

    return MovieInfo(
        path=str(path.resolve()),
        filename=path.name,
        size_bytes=path.stat().st_size,
        format_name=format_data.get("format_name"),
        duration_seconds=_float(format_data.get("duration")),
        bitrate=_integer(format_data.get("bit_rate")),
        video_streams=videos,
        audio_streams=audios,
        subtitle_streams=subtitles,
        chapters=chapters,
    )


def movie_to_json(movie: MovieInfo) -> str:
    return json.dumps(asdict(movie), indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect a movie with ffprobe."
    )

    parser.add_argument("movie", help="Path to the movie file.")
    args = parser.parse_args()

    print(movie_to_json(probe_movie(args.movie)))
