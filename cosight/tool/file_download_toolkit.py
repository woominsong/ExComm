# Copyright 2025 ZTE Corporation.
# All Rights Reserved.
#
#    Licensed under the Apache License, Version 2.0 (the "License"); you may
#    not use this file except in compliance with the License. You may obtain
#    a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#    License for the specific language governing permissions and limitations
#    under the License.

# -*- coding: utf-8 -*-
from urllib.parse import urlparse
import os
import requests
from tqdm import tqdm
import subprocess
import re

from cosight.gate.format_gate import format_check


@format_check()
def download_file(url, dest_path, workspace_path=None):
    # Determine the workspace directory
    if workspace_path is None:
        workspace_path = os.getenv("WORKSPACE_PATH") or os.getcwd()
    
    # If dest_path is relative, make it relative to workspace_path
    if not os.path.isabs(dest_path):
        dest_path = os.path.join(workspace_path, dest_path)
    
    chunk_size = 1024
    # If file exists, overwrite (delete and re-download)
    if os.path.exists(dest_path):
        print(f"⚠️ File already exists, overwriting: {dest_path}")
        os.remove(dest_path)
    # Initiate request to get file size
    try:
        response = requests.get(url, stream=True, timeout=300)
        if response.status_code != 200 and response.status_code != 404:
            raise requests.RequestException(f"Status code {response.status_code}")
    except requests.RequestException as e:
        print(f"Download request failed for {url}: {e}. Fallback to ScrapingDog...")
        response = requests.get(
            "https://api.scrapingdog.com/scrape",
            params={
                "api_key": os.environ.get("SCRAPINGDOG_API_KEY"),
                "url": url,
                "dynamic": "false"
            },
            stream=True,
            timeout=300
        )
    
    with response:
        response.raise_for_status()
        total_size = int(response.headers.get('Content-Length', 0))

        with open(dest_path, 'wb') as f, tqdm(
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
                desc=os.path.basename(dest_path)
        ) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

    print(f"\n✅ Download complete: {dest_path}")
    return f"\n✅ Download complete: {dest_path}"


def get_filename_from_url(url):
    parsed_url = urlparse(url)
    return os.path.basename(parsed_url.path)


def is_youtube_url(url):
    """
    Determine if it is a YouTube video link
    """
    parsed = urlparse(url)
    return "youtube.com" in parsed.netloc or "youtu.be" in parsed.netloc


def sanitize_filename(title):
    """
    Simple cleanup of illegal characters to ensure valid filename
    """
    return re.sub(r'[\\/*?:"<>|]', "", title)


def get_video_title(url):
    """
    Get video title (used to build filename)
    """
    try:
        result = subprocess.run(
            ["yt-dlp", "--get-title", "--no-playlist", url],
            capture_output=True, text=True, check=True
        )
        title = result.stdout.strip()
        return sanitize_filename(title)
    except subprocess.CalledProcessError:
        return "default_name"


def download_youtube_audio_and_subs(url, lang="en", output_dir=".", workspace_path=None):
    """
    Download YouTube audio and auto-subtitles, and return the absolute path of the downloaded audio
    """
    # Determine the workspace directory
    if workspace_path is None:
        workspace_path = os.getenv("WORKSPACE_PATH") or os.getcwd()
    
    # If output_dir is relative or ".", use workspace_path
    if output_dir == "." or not os.path.isabs(output_dir):
        output_dir = workspace_path
    
    if not is_youtube_url(url):
        print("⚠️ This link is not a valid YouTube video link, skipped.")
        return None

    title = get_video_title(url)
    if not title:
        print("❌ Unable to get video title, the link might be invalid.")
        return None

    output_path = os.path.abspath(os.path.join(output_dir, f"{title}.mp4"))  # yt-dlp default audio format is often .webm or .m4a

    try:
        command = [
            "yt-dlp",
            "--write-auto-sub",
            "--no-playlist",
            "-o", output_path,
            url
        ]

        print(f"⏳ Downloading: {title} ...")
        subprocess.run(command, check=True)
        print(f"✅ Download complete! File path: {output_path}")
        compress_output_path = os.path.abspath(os.path.join(output_dir, f"{title}_compress.mp4"))
        compress_video_for_openai(output_path, compress_output_path)
        return compress_output_path

    except subprocess.CalledProcessError as e:
        print("❌ Download failed, please check if yt-dlp is installed correctly and if the video URL is valid.")
        print("Error message:", e)
        return None


def compress_video_for_openai(input_path, output_path=None, duration=30, width=640, fps=1, crf=24):
    """
    Compress video and ensure it can play normally.
    :param input_path: Original video path
    :param output_path: Output path (default adds _compressed suffix in the same directory)
    :param duration: Duration to keep (seconds)
    :param width: Compressed video width (height is automatically proportional)
    :param fps: Output video frame rate
    :param crf: Compression quality (larger is blurrier, recommended 24~30)
    :return: Absolute path of the output video
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")

    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_compressed.mp4"

    output_path = os.path.abspath(output_path)

    command = [
        "ffmpeg",
        "-y",  # Overwrite existing output file
        "-i", input_path,
        "-t", str(duration),  # Keep the first N seconds
        "-vf", f"scale={width}:-1,fps={fps}",  # Compress resolution and frame rate
        "-c:v", "libx264",  # Use common video encoder
        "-preset", "veryfast",  # Encoding speed
        "-crf", str(crf),  # Control video quality (larger is blurrier)
        "-c:a", "aac",  # Use AAC audio encoder for better compatibility
        "-b:a", "192k",  # Set audio bitrate
        "-movflags", "+faststart",  # Move metadata to the front for streaming support
        output_path
    ]

    try:
        print("🎬 Compressing video, please wait...")
        subprocess.run(command, check=True)
        print(f"✅ Compression complete! Output path: {output_path}")
        return output_path
    except subprocess.CalledProcessError as e:
        print("❌ Video compression failed, please check if ffmpeg is installed correctly.")
        print("Error message:", e)
        return None
