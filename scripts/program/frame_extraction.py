import csv
import math
import os
import cv2

# ================= CONFIGURATION =================
VIDEO_FOLDER = "input_videos"  # Folder containing your source videos
OUTPUT_DIR = "pothole_dataset"  # Main output folder
IMAGES_SUBDIR = "images"  # Subfolder for extracted frames
CSV_FILENAME = "dataset.csv"  # Output CSV filename
TARGET_FPS = 30  # Desired extraction rate (frames per second)
SUPPORTED_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv")
# =================================================


def get_manual_label(video_name):
    """Prompts the user via terminal to classify the video."""
    while True:
        user_input = (
            input(f"\nDoes '{video_name}' contain potholes? (y/n): ")
            .strip()
            .lower()
        )
        if user_input in ("y", "yes", "1"):
            return 1
        elif user_input in ("n", "no", "0"):
            return 0
        else:
            print(
                "Invalid input. Please enter 'y' for yes or 'n' for no."
            )


def get_existing_state(csv_path):
    """Checks if dataset.csv already exists so new videos can be appended safely."""
    if not os.path.exists(csv_path):
        return 0, False

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        if len(reader) <= 1:  # Empty or only header exists
            return 0, True
        # Get the last index and increment by 1
        last_index = int(reader[-1][0])
        return last_index + 1, True


def process_videos():
    images_dir = os.path.join(OUTPUT_DIR, IMAGES_SUBDIR)
    csv_path = os.path.join(OUTPUT_DIR, CSV_FILENAME)

    # Create directories if they do not exist
    os.makedirs(VIDEO_FOLDER, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)

    # Find all video files in the input folder
    video_files = [
        f
        for f in sorted(os.listdir(VIDEO_FOLDER))
        if f.lower().endswith(SUPPORTED_EXTENSIONS)
    ]

    if not video_files:
        print(
            f"No videos found in '{VIDEO_FOLDER}/'. Place your videos there and run again."
        )
        return

    # Resume index numbering if appending to an existing dataset
    current_index, csv_exists = get_existing_state(csv_path)

    with open(csv_path, mode="a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)

        # Write header only if creating a new CSV
        if not csv_exists:
            writer.writerow(["index", "image", "pothole"])

        print(f"Found {len(video_files)} video(s) in '{VIDEO_FOLDER}/'.")

        for video_file in video_files:
            video_path = os.path.join(VIDEO_FOLDER, video_file)

            # Ask user for manual label
            label = get_manual_label(video_file)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Error: Could not open '{video_file}'. Skipping...")
                continue

            native_fps = cap.get(cv2.CAP_PROP_FPS)
            if native_fps <= 0:
                print(
                    f"Warning: Could not detect FPS for '{video_file}', defaulting to {TARGET_FPS} FPS."
                )
                native_fps = TARGET_FPS

            # Calculate frame sampling step to achieve 30 FPS
            # If video is 60 FPS, step = 2 (saves every 2nd frame -> 30 FPS)
            # If video is 30 FPS or lower, step = 1 (saves every available frame)
            frame_step = max(1, round(native_fps / TARGET_FPS))

            frame_count = 0
            saved_count = 0

            print(
                f"Processing '{video_file}' (Native FPS: {native_fps:.2f} | Label: {label})..."
            )

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count % frame_step == 0:
                    image_name = f"frame_{current_index:06d}.jpg"
                    image_save_path = os.path.join(images_dir, image_name)
                    relative_image_path = f"{IMAGES_SUBDIR}/{image_name}"

                    # Save frame as JPG
                    cv2.imwrite(image_save_path, frame)

                    # Write row to CSV: index, image, pothole
                    writer.writerow([current_index, relative_image_path, label])

                    current_index += 1
                    saved_count += 1

                frame_count += 1

            cap.release()
            print(
                f"Done! Extracted {saved_count} frames from '{video_file}'."
            )

    print(
        f"\nAll done! Dataset saved to '{csv_path}' (Total images indexed: {current_index})."
    )


if __name__ == "__main__":
    process_videos()