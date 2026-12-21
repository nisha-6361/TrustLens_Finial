# ============================================================
# TRUSTLENS 2.0
# FRAME-BY-FRAME VIDEO FORENSICS
# ============================================================

import cv2
import numpy as np
from pathlib import Path


def analyze_video_forensics(
    video_path,
    interval_seconds=1.0,
    max_frames=300
):
    """
    Extracts and screens video frames for:
    - Face visibility
    - Frame-to-frame visual changes
    - Sharpness variations
    - Brightness variations
    - Suspicious timestamps
    - Frame previews for dashboard display

    The analysis is heuristic and is not a trained
    deepfake detector.
    """

    video_path = str(video_path)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(
            "Could not open or decode the video file."
        )

    fps = float(
        cap.get(cv2.CAP_PROP_FPS) or 0
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
    )

    if fps <= 0 or total_frames <= 0:
        cap.release()

        raise ValueError(
            "Video FPS or frame count is invalid."
        )

    duration_seconds = total_frames / fps

    # Extract frames at the specified time interval
    interval_seconds = max(
        0.25,
        float(interval_seconds)
    )

    frame_step = max(
        1,
        int(fps * interval_seconds)
    )

    frame_indices = list(
        range(0, total_frames, frame_step)
    )

    # Limit the number of frames for performance
    if len(frame_indices) > max_frames:
        selected_positions = np.linspace(
            0,
            len(frame_indices) - 1,
            max_frames,
            dtype=int
        )

        frame_indices = [
            frame_indices[position]
            for position in selected_positions
        ]

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    if face_cascade.empty():
        cap.release()

        raise RuntimeError(
            "OpenCV Haar face detector could not be loaded."
        )

    results = []

    previous_gray = None

    for frame_index in frame_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if not success or frame is None:
            continue

        timestamp = frame_index / fps

        # Resize for efficient analysis
        analysis_frame = cv2.resize(
            frame,
            (320, 240)
        )

        gray = cv2.cvtColor(
            analysis_frame,
            cv2.COLOR_BGR2GRAY
        )

        # Face detection
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(30, 30)
        )

        face_count = len(faces)

        # Frame sharpness
        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        # Frame brightness
        brightness = float(
            np.mean(gray)
        )

        # Frame-to-frame difference
        if previous_gray is None:
            frame_difference = 0.0
        else:
            frame_difference = float(
                np.mean(
                    cv2.absdiff(
                        gray,
                        previous_gray
                    )
                ) / 255.0
            )

        previous_gray = gray.copy()

        # Draw detected faces for preview
        preview = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        for (x, y, w, h) in faces:

            cv2.rectangle(
                preview,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        cv2.putText(
            preview,
            f"Time: {timestamp:.2f}s",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        results.append({
            "frame_index": int(frame_index),

            "timestamp_sec": round(
                float(timestamp),
                2
            ),

            "face_count": int(face_count),

            "sharpness": round(
                sharpness,
                3
            ),

            "brightness": round(
                brightness,
                3
            ),

            "frame_difference": round(
                frame_difference,
                5
            ),

            "preview": preview
        })

    cap.release()

    if not results:
        raise ValueError(
            "No readable frames were extracted."
        )

    # Convert metrics to arrays
    differences = np.asarray(
        [
            item["frame_difference"]
            for item in results
        ],
        dtype=float
    )

    sharpness_values = np.asarray(
        [
            item["sharpness"]
            for item in results
        ],
        dtype=float
    )

    brightness_values = np.asarray(
        [
            item["brightness"]
            for item in results
        ],
        dtype=float
    )

    # Robust deviation function
    def robust_deviation(values):

        median = float(
            np.median(values)
        )

        mad = float(
            np.median(
                np.abs(values - median)
            )
        )

        scale = max(
            1.4826 * mad,
            float(np.std(values)) * 0.25,
            1e-6
        )

        return np.clip(
            np.abs(values - median) / (4.0 * scale),
            0.0,
            1.0
        )

    difference_deviation = robust_deviation(
        differences
    )

    sharpness_deviation = robust_deviation(
        sharpness_values
    )

    brightness_deviation = robust_deviation(
        brightness_values
    )

    # Combined visual change score
    anomaly_scores = np.clip(
        0.50 * difference_deviation
        + 0.30 * sharpness_deviation
        + 0.20 * brightness_deviation,
        0.0,
        1.0
    )

    suspicious_threshold = 0.75

    suspicious_indices = np.where(
        anomaly_scores >= suspicious_threshold
    )[0].tolist()

    # Add anomaly score to each frame
    for i, item in enumerate(results):

        item["anomaly_score"] = round(
            float(anomaly_scores[i]),
            3
        )

        item["suspicious"] = bool(
            anomaly_scores[i] >= suspicious_threshold
        )

    # Group neighboring suspicious frames into time segments
    suspicious_segments = []

    if suspicious_indices:

        groups = [
            [suspicious_indices[0]]
        ]

        for idx in suspicious_indices[1:]:

            if idx <= groups[-1][-1] + 1:
                groups[-1].append(idx)

            else:
                groups.append([idx])

        for group in groups:

            first_frame = results[group[0]]
            last_frame = results[group[-1]]

            suspicious_segments.append({
                "start_sec": round(
                    float(first_frame["timestamp_sec"]),
                    2
                ),

                "end_sec": round(
                    min(
                        duration_seconds,
                        float(
                            last_frame["timestamp_sec"]
                            + interval_seconds
                        )
                    ),
                    2
                ),

                "peak_anomaly_score": round(
                    float(
                        np.max(anomaly_scores[group])
                    ),
                    3
                ),

                "frame_indices": [
                    results[index]["frame_index"]
                    for index in group
                ]
            })

    # Face visibility percentage
    face_detected_frames = sum(
        1
        for item in results
        if item["face_count"] > 0
    )

    face_visibility_ratio = (
        face_detected_frames / len(results)
    )

    notes = [
        f"Extracted {len(results)} frames for screening.",

        f"Face detected in "
        f"{face_visibility_ratio:.1%} "
        f"of sampled frames.",

        "Frame differences, sharpness and brightness "
        "were analyzed for unusual changes.",

        "Suspicious timestamps are heuristic candidates "
        "for human review."
    ]

    if suspicious_segments:

        notes.append(
            f"{len(suspicious_segments)} suspicious "
            f"time interval(s) were shortlisted."
        )

    else:

        notes.append(
            "No sampled frames crossed the "
            "visual anomaly review threshold."
        )

    return {
        "available": True,

        "video_path": video_path,

        "duration_sec": round(
            duration_seconds,
            2
        ),

        "fps": round(
            fps,
            2
        ),

        "resolution": (
            f"{width}x{height}"
        ),

        "total_video_frames": int(
            total_frames
        ),

        "sampled_frame_count": len(
            results
        ),

        "face_visibility_ratio": round(
            face_visibility_ratio,
            3
        ),

        "frames": results,

        "suspicious_segments": suspicious_segments,

        "notes": notes
    }