#!/usr/bin/env python3
"""
video_to_dataset.py
===================
Builds a labelled image dataset (for pothole detection) from video files.

For every video the script:
  1. Asks you (in the terminal) whether the video contains potholes (y/n).
  2. Extracts frames at 30 frames per second (or every frame, if the video's
     native FPS is 30 or lower).
  3. Saves the frames as JPEGs into one shared folder with unique, sequential
     names (frame_000001.jpg, frame_000002.jpg, ...), so nothing is overwritten
     across videos or across separate runs.
  4. Appends one row per frame to dataset.csv with the columns:
         index,image,pothole

Required packages
-----------------
    pip install opencv-python

(only the standard library `csv` module is used for the CSV file.)

Usage
-----
    python video_to_dataset.py                      # prompts for a folder / file
    python video_to_dataset.py path/to/videos       # process every video in a folder
    python video_to_dataset.py path/to/clip.mp4     # process a single video
    python video_to_dataset.py videos -o my_dataset # custom output directory

Output layout
-------------
    dataset/
    ├── images/
    │   ├── frame_000001.jpg
    │   ├── frame_000002.jpg
    │   └── ...
    └── dataset.csv        (index,image,pothole)
"""

import argparse
import csv
import os
import re
import sys

import cv2

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
TARGET_FPS = 30                                   # frames saved per second of video
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v")
CSV_NAME = "dataset.csv"
CSV_HEADER = ["index", "image", "pothole"]
IMAGES_SUBDIR = "images"
FRAME_PATTERN = re.compile(r"^frame_(\d+)\.jpg$", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def find_videos(path):
    """Return a sorted list of video file paths from a folder or a single file."""
    if os.path.isfile(path):
        if path.lower().endswith(VIDEO_EXTENSIONS):
            return [path]
        return []
    if os.path.isdir(path):
        return sorted(
            os.path.join(path, name)
            for name in os.listdir(path)
            if name.lower().endswith(VIDEO_EXTENSIONS)
        )
    return []


def ask_pothole_label(video_name):
    """
    Ask the user whether the video contains potholes.
    Accepts y/yes/n/no in any case; keeps asking until the input is valid.
    Returns 1 for yes, 0 for no.
    """
    while True:
        answer = input(f'Does "{video_name}" contain potholes? (y/n): ').strip().lower()
        if answer in ("y", "yes"):
            return 1
        if answer in ("n", "no"):
            return 0
        print("  Invalid input. Please type 'y' for yes or 'n' for no.")


def get_next_counters(images_dir, csv_path):
    """
    Work out where to continue numbering so repeated runs never overwrite data.

    Returns (next_row_index, next_frame_number):
      - next_row_index   : the next CSV 'index' value (starts at 0)
      - next_frame_number: the next number used in frame_XXXXXX.jpg (starts at 1)
    """
    next_row_index = 0

    # Continue the CSV index after the last existing row, if the file exists.
    if os.path.isfile(csv_path):
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    next_row_index = max(next_row_index, int(row["index"]) + 1)
                except (ValueError, KeyError, TypeError):
                    continue  # ignore malformed rows

    # Also look at the images already on disk (in case the CSV was deleted/edited).
    highest_frame = 0
    for name in os.listdir(images_dir):
        match = FRAME_PATTERN.match(name)
        if match:
            highest_frame = max(highest_frame, int(match.group(1)))

    # Frame numbers start at 1 and must be unique, so take the larger candidate.
    next_frame_number = max(highest_frame + 1, next_row_index + 1)
    return next_row_index, next_frame_number


def extract_frames(video_path, label, images_dir, csv_writer, csv_file,
                   next_row_index, next_frame_number):
    """
    Extract frames from one video at TARGET_FPS, save them as JPEGs and write
    one CSV row per saved frame.

    Sampling is time based: a frame is saved whenever the video timestamp
    reaches the next 1/30 s slot. This gives a consistent 30 frames per second
    even when the native FPS is not an integer multiple of 30 (e.g. 59.94, 60,
    120). If the native FPS is <= 30, every frame is saved (we never duplicate
    frames to "invent" extra ones).

    Returns (saved_count, next_row_index, next_frame_number).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("  [!] Could not open this video - skipping.")
        return 0, next_row_index, next_frame_number

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Some containers report 0/NaN FPS; fall back to saving every frame.
    if not native_fps or native_fps != native_fps or native_fps <= 0:
        print("  [!] Native FPS unavailable - saving every frame.")
        native_fps = TARGET_FPS

    save_every_frame = native_fps <= TARGET_FPS
    if save_every_frame:
        print(f"  Native FPS: {native_fps:.2f} (<= {TARGET_FPS}) -> saving every frame")
    else:
        print(f"  Native FPS: {native_fps:.2f} -> sampling {TARGET_FPS} frames per second "
              f"(about 1 of every {native_fps / TARGET_FPS:.2f} frames)")
    print(f"  Total frames in video: {total_frames if total_frames > 0 else 'unknown'}")

    saved = 0
    frame_pos = 0                       # index of the frame currently read
    next_save_time = 0.0                # video time (s) at which we save next
    step = 1.0 / TARGET_FPS             # time between saved frames (s)
    eps = 1e-9                          # guards against float rounding errors

    while True:
        ok, frame = cap.read()
        if not ok:
            break                       # end of video (or read error)

        timestamp = frame_pos / native_fps
        frame_pos += 1

        # Decide whether this frame should be kept.
        if not save_every_frame:
            if timestamp + eps < next_save_time:
                continue
            next_save_time += step

        filename = f"frame_{next_frame_number:06d}.jpg"
        out_path = os.path.join(images_dir, filename)

        if not cv2.imwrite(out_path, frame):
            print(f"  [!] Failed to write {out_path} - skipping frame.")
            continue

        # Path stored in the CSV is relative to the dataset folder.
        relative_path = f"{IMAGES_SUBDIR}/{filename}"
        csv_writer.writerow([next_row_index, relative_path, label])

        next_row_index += 1
        next_frame_number += 1
        saved += 1

        # Lightweight in-place progress indicator.
        if saved % 100 == 0:
            print(f"  ... {saved} frames saved", end="\r", flush=True)

    cap.release()
    csv_file.flush()                    # make sure rows hit the disk
    return saved, next_row_index, next_frame_number


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Create a labelled image dataset from videos.")
    parser.add_argument("input", nargs="?", help="Folder of videos or a single video file")
    parser.add_argument("-o", "--output", default="dataset",
                        help="Output directory (default: dataset)")
    args = parser.parse_args()

    # Ask for the input path interactively if it wasn't given on the command line.
    input_path = args.input or input("Enter a folder of videos (or a single video file): ").strip().strip('"')
    videos = find_videos(input_path)
    if not videos:
        print(f"No videos ({', '.join(VIDEO_EXTENSIONS)}) found at: {input_path}")
        sys.exit(1)

    # Create output directories automatically.
    images_dir = os.path.join(args.output, IMAGES_SUBDIR)
    os.makedirs(images_dir, exist_ok=True)
    csv_path = os.path.join(args.output, CSV_NAME)

    # Continue numbering from any previous run.
    next_row_index, next_frame_number = get_next_counters(images_dir, csv_path)
    csv_is_new = not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0

    print(f"\nFound {len(videos)} video(s). Output folder: {os.path.abspath(args.output)}")
    if not csv_is_new:
        print(f"Appending to existing {CSV_NAME} (next index: {next_row_index})")

    total_saved = 0
    with open(csv_path, "a", newline="") as csv_file:
        writer = csv.writer(csv_file)
        if csv_is_new:
            writer.writerow(CSV_HEADER)         # exact header: index,image,pothole
            csv_file.flush()

        for number, video_path in enumerate(videos, start=1):
            video_name = os.path.basename(video_path)
            print(f"\n[{number}/{len(videos)}] {video_name}")

            # Manual label for the whole video (asked before extraction).
            label = ask_pothole_label(video_name)
            print(f"  Label set to {label} ({'pothole' if label else 'no pothole'})")

            saved, next_row_index, next_frame_number = extract_frames(
                video_path, label, images_dir, writer, csv_file,
                next_row_index, next_frame_number,
            )
            total_saved += saved
            print(f"  Done: {saved} frames saved. CSV updated "
                  f"({CSV_NAME} now has {next_row_index} rows).")

    print("\n" + "=" * 50)
    print(f"Finished. {total_saved} new frames from {len(videos)} video(s).")
    print(f"Images: {os.path.abspath(images_dir)}")
    print(f"CSV   : {os.path.abspath(csv_path)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user. Rows already written to the CSV are kept.")