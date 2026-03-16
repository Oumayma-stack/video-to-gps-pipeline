from argparse import Namespace
import os

from vibe.demo import main


def run_vibe_on_video(
    video_path,
    output_folder="results",
    tracking_method="bbox",
    detector="yolo",
    yolo_img_size=416,
    tracker_batch_size=12,
    staf_dir=None,
    vibe_batch_size=450,
    display=False,
    run_smplify=False,
    no_render=True,
    wireframe=False,
    sideview=False,
    save_obj=False,
    smooth=False,
    smooth_min_cutoff=0.004,
    smooth_beta=0.7,
    person_id=None,
):
    """
    Run VIBE on a video and return the 3D keypoints for one person.

    Parameters
    ----------
    video_path : str
        Path to the input video.
    output_folder : str
        Temporary output folder required by the VIBE demo code.
    tracking_method : str
        'bbox' or 'pose'.
    detector : str
        'yolo' or 'maskrcnn'.
    yolo_img_size : int
        Input image size for YOLO detector.
    tracker_batch_size : int
        Batch size for the tracker.
    staf_dir : str or None
        Path to STAF/OpenPose tracking folder if tracking_method='pose'.
    vibe_batch_size : int
        Batch size for VIBE.
    display : bool
        Whether to display intermediate visualizations.
    run_smplify : bool
        Whether to run SMPLify refinement.
    no_render : bool
        If True, disables final video rendering.
    wireframe : bool
        Whether to render wireframes.
    sideview : bool
        Whether to render a side view.
    save_obj : bool
        Whether to save .obj meshes.
    smooth : bool
        Whether to smooth predictions.
    smooth_min_cutoff : float
        One Euro filter min cutoff.
    smooth_beta : float
        One Euro filter beta.
    person_id : int or None
        If None, automatically selects the person with the longest track.

    Returns
    -------
    keypoints_3d : np.ndarray
        Shape (n_frames, 49, 3)

    Raises
    ------
    FileNotFoundError
        If the video file does not exist.
    ValueError
        If VIBE returns no detected person.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    os.makedirs(output_folder, exist_ok=True)

    args = Namespace(
        vid_file=video_path,
        output_folder=output_folder,
        tracking_method=tracking_method,
        detector=detector,
        yolo_img_size=yolo_img_size,
        tracker_batch_size=tracker_batch_size,
        staf_dir=staf_dir if staf_dir is not None else "",
        vibe_batch_size=vibe_batch_size,
        display=display,
        run_smplify=run_smplify,
        no_render=no_render,
        wireframe=wireframe,
        sideview=sideview,
        save_obj=save_obj,
        smooth=smooth,
        smooth_min_cutoff=smooth_min_cutoff,
        smooth_beta=smooth_beta,
    )

    vibe_results = main(args)

    if not vibe_results:
        raise ValueError("VIBE did not detect any valid person in the video.")

    if person_id is None:
        person_id = max(
            vibe_results.keys(),
            key=lambda pid: vibe_results[pid]["joints3d"].shape[0]
        )

    if person_id not in vibe_results:
        raise ValueError(f"person_id {person_id} not found in VIBE results.")

    keypoints_3d = vibe_results[person_id]["joints3d"]
    return keypoints_3d