import numpy as np
import cv2


def compute_joint_velocities(joints3d, fps, joint_indices):
    """
    Compute per-axis velocities for selected joints.

    Parameters
    ----------
    joints3d : np.ndarray
        Shape (n_frames, n_joints, 3)
    fps : float
        Video frame rate
    joint_indices : list[int]
        Indices of joints for which to compute velocities

    Returns
    -------
    dict
        Dictionary indexed by joint id, each containing:
        x, y, z, vx, vy, vz, speed
    """
    if joints3d.ndim != 3 or joints3d.shape[2] != 3:
        raise ValueError("joints3d must have shape (n_frames, n_joints, 3)")

    if fps <= 0:
        raise ValueError("fps must be strictly positive")

    dt = 1.0 / fps
    results = {}

    for joint_idx in joint_indices:
        pos = joints3d[:, joint_idx, :]  # shape (n_frames, 3)

        vel = np.zeros_like(pos, dtype=np.float32)
        vel[1:] = (pos[1:] - pos[:-1]) / dt
        vel[0] = vel[1] if len(vel) > 1 else 0.0

        results[joint_idx] = {
            "x": pos[:, 0],
            "y": pos[:, 1],
            "z": pos[:, 2],
            "vx": vel[:, 0],
            "vy": vel[:, 1],
            "vz": vel[:, 2],
            "speed": np.linalg.norm(vel, axis=1),
        }

    return results


def build_cycle_detection_features(joints3d, fps, foot_joint_indices):
    """
    Build the input features for the cycle detection model.

    Parameters
    ----------
    joints3d : np.ndarray
        Shape (n_frames, n_joints, 3)
    fps : float
        Video frame rate
    foot_joint_indices : list[int]
        Foot joint indices

    Returns
    -------
    dict
        Contains raw foot keypoints and their velocities
    """
    foot_velocities = compute_joint_velocities(
        joints3d=joints3d,
        fps=fps,
        joint_indices=foot_joint_indices,
    )

    foot_positions = joints3d[:, foot_joint_indices, :]  # (n_frames, n_foot_joints, 3)

    return {
        "foot_positions": foot_positions,
        "foot_velocities": foot_velocities,
    }


def detect_cycles_from_features(features):
    """
    Placeholder for the gait cycle detection model.

    Parameters
    ----------
    features : dict
        Output of build_cycle_detection_features

    Returns
    -------
    list[list[int]]
        List of [start_frame, end_frame] (cycle intervals)
    """
    # TODO: replace with the actual model call
    # Example output: 3 cycles detected at frames 0-30, 31-60, 61-90
    detected_cycles = [[0, 30], [31, 60], [61, 90]]
    return detected_cycles

def get_video_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps

def detect_cycles(keypoints_3d, fps, foot_joint_indices):
    """
    Detect gait cycles from 3D keypoints.

    Parameters
    ----------
    keypoints_3d : np.ndarray
        Shape (n_frames, n_joints, 3)
    fps : float, optional
        Video frame rate
    foot_joint_indices : list[int]
        Indices of the foot joints

    Returns
    -------
    list[list[int]]
        List of detected cycles, each as [start_frame, end_frame]
    """
    
    features = build_cycle_detection_features(
        joints3d=keypoints_3d,
        fps=fps,
        foot_joint_indices=foot_joint_indices,
    )

    detected_cycles = detect_cycles_from_features(features)
    return detected_cycles


def time_sequence_normalisation(n_instants, data):
    """
    Resample a temporal sequence to a fixed number of instants.

    Parameters
    ----------
    n_instants : int
        Target number of temporal instants
    data : np.ndarray
        Shape (T, D)

    Returns
    -------
    np.ndarray
        Shape (n_instants, D)
    """
    if data.ndim != 2:
        raise ValueError("data must have shape (T, D)")

    if data.shape[0] < 2:
        raise ValueError("data must contain at least 2 time steps")

    n_features = data.shape[1]
    out = np.zeros((n_instants, n_features), dtype=np.float32)

    old_x = np.linspace(0, 100, data.shape[0])
    new_x = np.linspace(0, 100, n_instants)

    for i in range(n_features):
        out[:, i] = np.interp(new_x, old_x, data[:, i])

    return out


def normalize_cycle_temporally(cycle_keypoints, n_instants=101):
    """
    Temporal normalization of one cycle.

    Parameters
    ----------
    cycle_keypoints : np.ndarray
        Shape (T, n_joints, 3)
    n_instants : int
        Target number of normalized instants

    Returns
    -------
    np.ndarray
        Shape (n_instants, n_joints, 3)
    """
    n_joints = cycle_keypoints.shape[1]
    out = np.zeros((n_instants, n_joints, 3), dtype=np.float32)

    for j in range(n_joints):
        out[:, j, :] = time_sequence_normalisation(n_instants, cycle_keypoints[:, j, :])

    return out


def extract_and_normalize_cycles(
    keypoints_3d,
    cycles,
    n_instants=101,   
):
    """
    Extract gait cycles and normalize them.

    Parameters
    ----------
    keypoints_3d : np.ndarray
        Shape (n_frames, n_joints, 3)
    cycles : list[list[int]]
        List of [start_frame, end_frame]
    n_instants : int
        Number of normalized temporal instants per cycle
    apply_spatial_normalization : bool
        Whether to center keypoints on a root joint
    root_idx : int
        Root joint index for spatial normalization

    Returns
    -------
    np.ndarray
        Shape (n_cycles, n_instants, n_joints, 3)
    """
    if keypoints_3d.ndim != 3 or keypoints_3d.shape[2] != 3:
        raise ValueError("keypoints_3d must have shape (n_frames, n_joints, 3)")

    all_cycles = []

    for start, end in cycles:
        start = max(0, int(start))
        end = min(int(end), keypoints_3d.shape[0])

        if end - start < 2:
            continue

        cycle_data = keypoints_3d[start:end]  # (T, n_joints, 3)
 
        cycle_data = normalize_cycle_temporally(
            cycle_keypoints=cycle_data,
            n_instants=n_instants,
        )

        all_cycles.append(cycle_data)

    if len(all_cycles) == 0:
        return np.empty((0, n_instants, keypoints_3d.shape[1], 3), dtype=np.float32)

    return np.stack(all_cycles, axis=0)


def preprocess_gait_cycles(
    keypoints_3d,
    fps=30,
    foot_joint_indices=None,
    n_instants=101,
    apply_spatial_normalization=True,
    root_idx=0,
):
    """
    Full preprocessing pipeline:
    keypoints_3d → cycle detection → cycle extraction → normalization

    Parameters
    ----------
    keypoints_3d : np.ndarray
        Shape (n_frames, n_joints, 3)
    fps : float
        Video frame rate
    foot_joint_indices : list[int], optional
        Foot joint indices used for cycle detection
    n_instants : int
        Number of normalized instants per cycle
    apply_spatial_normalization : bool
        Whether to apply root-centering
    root_idx : int
        Root joint index for spatial normalization

    Returns
    -------
    dict
        {
            "detected_cycles": ...,
            "normalized_cycles": ...,
        }
    """
    print("Step 1 — Detecting gait cycles...")
    detected_cycles = detect_cycles(
        keypoints_3d=keypoints_3d,
        fps=fps,
        foot_joint_indices=foot_joint_indices,
    )

    if len(detected_cycles) == 0:
        raise ValueError("No gait cycles detected.")

    print("Detected cycles:", detected_cycles)

    print("Step 2 — Extracting and normalizing cycles...")
    normalized_cycles = extract_and_normalize_cycles(
        keypoints_3d=keypoints_3d,
        cycles=detected_cycles,
        n_instants=n_instants,
        apply_spatial_normalization=apply_spatial_normalization,
        root_idx=root_idx,
    )

    print("Normalized cycles shape:", normalized_cycles.shape)

    return {
        "detected_cycles": detected_cycles,
        "normalized_cycles": normalized_cycles,
    }