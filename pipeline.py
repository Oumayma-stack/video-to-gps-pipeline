
from extract_keypoints import run_vibe_on_video
from preprocessing import detect_cycles, extract_and_normalize_cycles, get_video_fps
import sys


def run_gait_pipeline(video_path):
    """
    Complete pipeline:
    video -> VIBE -> cycle detection -> cycle normalization -> GPS prediction

    Parameters
    ----------
    video_path : str
        Path to the input video

    Returns
    -------
    GPS predictions for each detected cycle 
    """

    print("Step 1 — Extracting 3D keypoints with VIBE...")
    keypoints_3d = run_vibe_on_video(video_path)

    print("Keypoints shape:", keypoints_3d.shape)

    print("Step 2 — Detecting gait cycles...")
    fps = get_video_fps(video_path)
    foot_joint_indices = [39, 41, 28, 29, 26, 30, 25, 21, 24, 19, 22, 20, 23]  # SSee README for details on joint indices
    detected_cycles = detect_cycles(keypoints_3d, fps=fps, foot_joint_indices=foot_joint_indices)

    if len(detected_cycles) == 0:
        raise ValueError("No gait cycles detected")

    print("Detected cycles:", detected_cycles)

    print("Step 3 — Temporal normalization of cycles...")
    normalized_cycles = extract_and_normalize_cycles(
        keypoints_3d,
        detected_cycles
    )

    print("Normalized cycles shape:", normalized_cycles.shape)

    print("Step 4 — Predicting GPS from normalized cycles")
    
        # Future step
    # return predicted_gps


if __name__ == "__main__":

    video_path = sys.argv[1]
    normalized_cycles = run_gait_pipeline(video_path)


    # Future step
    # gps_predictions = predict_gps_from_cycles(normalized_cycles)