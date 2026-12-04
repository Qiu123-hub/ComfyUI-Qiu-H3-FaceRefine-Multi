"""Adaptive multi-face and temporal-window nodes for MiniMax H3 FaceRefine."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch

import comfy.nested_tensor

from .nodes import (
    H3FaceStitch,
    _affine_crop,
    _detector_list,
    _load_detector,
    _mask_via_sampler_only,
    _renoised_inpaint,
    _smooth,
    _to_bgr_u8,
)
from .scheduler import (
    FaceTrack,
    build_tracks,
    chunked,
    h3_padded_length,
    interpolate_track,
    plan_windows,
    plan_progressive_windows,
    score_tracks,
)


_COLOURS = (
    (1.0, 0.18, 0.18),
    (0.20, 1.0, 0.28),
    (0.18, 0.55, 1.0),
    (1.0, 0.78, 0.12),
    (0.92, 0.20, 1.0),
    (0.15, 1.0, 0.95),
    (1.0, 0.46, 0.12),
    (0.55, 0.36, 1.0),
    (0.62, 1.0, 0.18),
)


def _scalar(value):
    """Unwrap the single-value lists received by an INPUT_IS_LIST node."""

    if isinstance(value, list):
        return value[0] if value else None
    return value


def _draw_box(preview: torch.Tensor, frame: int, box, colour):
    _B, height, width, _C = preview.shape
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    x0, x1 = max(0, min(width - 1, x0)), max(1, min(width, x1))
    y0, y1 = max(0, min(height - 1, y0)), max(1, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return
    thickness = 2
    value = torch.tensor(colour, dtype=preview.dtype, device=preview.device)
    preview[frame, y0 : min(y0 + thickness, y1), x0:x1, :3] = value
    preview[frame, max(y0, y1 - thickness) : y1, x0:x1, :3] = value
    preview[frame, y0:y1, x0 : min(x0 + thickness, x1), :3] = value
    preview[frame, y0:y1, max(x0, x1 - thickness) : x1, :3] = value


def _track_sharpness(images: torch.Tensor, track: FaceTrack) -> dict[int, float]:
    indices = [index for index, found in enumerate(track.detected) if found]
    if not indices:
        return {track.track_id: 0.0}
    if len(indices) > 12:
        indices = [indices[int(round(x))] for x in np.linspace(0, len(indices) - 1, 12)]
    values = []
    for index in indices:
        box = track.boxes[index]
        state = np.asarray(box, dtype=np.float64)
        x0, y0, x1, y1 = state
        side = max(8.0, max(x1 - x0, y1 - y0) * 1.25)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        height, width = images.shape[1:3]
        x = min(max(cx - side * 0.5, 0.0), max(0.0, width - side))
        y = min(max(cy - side * 0.5, 0.0), max(0.0, height - side))
        crop = _affine_crop(images[index : index + 1], (x, y, side, side), 96, 96)[0, ..., :3]
        gray = 0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]
        lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        values.append(float(lap.float().var().item()))
    raw = float(np.median(values)) if values else 0.0
    normalized = float(np.clip(np.log1p(raw * 2500.0) / 5.0, 0.0, 1.0))
    return {track.track_id: normalized}


def _grid_for_faces(face_count: int):
    side = 1 if face_count <= 1 else 2 if face_count <= 4 else 3
    return side, side


class H3AcceleratedFaceJobs:
    """Rank face tracks, split time, and emit mapped H3 atlas jobs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "face_pick": ("H3FACEPICK",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01}),
                "detector": (_detector_list(),),
                "confidence": ("FLOAT", {"default": 0.15, "min": 0.05, "max": 0.95, "step": 0.05}),
                "max_faces_to_refine": ("INT", {"default": 4, "min": 1, "max": 32, "step": 1}),
                "faces_per_atlas": ("INT", {"default": 4, "min": 1, "max": 9, "step": 1}),
                "atlas_size": ("INT", {"default": 768, "min": 384, "max": 1344, "step": 32}),
                "max_window_seconds": ("FLOAT", {"default": 5.5, "min": 1.0, "max": 15.0, "step": 0.25}),
                "window_overlap_seconds": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.05}),
                "crop_factor": ("FLOAT", {"default": 2.5, "min": 1.5, "max": 5.0, "step": 0.1}),
                "min_face_height_px": ("FLOAT", {"default": 12.0, "min": 4.0, "max": 256.0, "step": 1.0}),
                "min_visibility_ratio": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 1.0, "step": 0.05}),
                "skip_already_clear": ("BOOLEAN", {"default": False}),
                "clear_face_height_px": ("FLOAT", {"default": 140.0, "min": 32.0, "max": 512.0, "step": 4.0}),
                "track_max_gap": ("INT", {"default": 5, "min": 0, "max": 48, "step": 1}),
                "smooth_window": ("INT", {"default": 17, "min": 1, "max": 101, "step": 2}),
                "size_smooth_window": ("INT", {"default": 31, "min": 1, "max": 151, "step": 2}),
            }
        }

    RETURN_TYPES = ("IMAGE", "H3FACEXFORM", "IMAGE", "STRING", "INT", "INT", "INT", "INT", "INT")
    RETURN_NAMES = (
        "atlas_jobs", "job_transforms", "selection_preview", "plan_report",
        "widths", "heights", "frame_counts", "job_count", "selected_face_count",
    )
    OUTPUT_IS_LIST = (True, True, False, False, True, True, True, False, False)
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine/Accelerated"
    DESCRIPTION = (
        "Select the most useful faces, pack several into each H3 atlas pass, and split "
        "long clips into bounded temporal windows. Downstream H3 nodes map over the jobs."
    )

    def run(
        self, images, face_pick, fps, detector, confidence, max_faces_to_refine,
        faces_per_atlas, atlas_size, max_window_seconds, window_overlap_seconds,
        crop_factor, min_face_height_px, min_visibility_ratio, skip_already_clear,
        clear_face_height_px, track_max_gap, smooth_window, size_smooth_window,
        _progressive=False, _track_plan=None,
    ):
        import comfy.model_management as mm

        frame_count, height, width, _channels = images.shape
        if _track_plan is not None:
            segments = _track_plan[0]
        elif face_pick is not None:
            if int(face_pick.get("frames", -1)) != int(frame_count):
                raise ValueError("face_pick and images have different frame counts")
            all_boxes = [[[float(v) for v in box] for box in frame]
                         for frame in face_pick.get("boxes", [])]
            all_confs = [[float(v) for v in frame] for frame in face_pick.get("confs", [])]
            segments = [(int(a), int(b)) for a, b in face_pick.get("segments", [])]
        else:
            model = _load_detector(detector)
            all_boxes, all_confs = [], []
            for index in range(frame_count):
                mm.throw_exception_if_processing_interrupted()
                result = model.predict(_to_bgr_u8(images[index]), conf=float(confidence), verbose=False)[0]
                all_boxes.append([[float(v) for v in box] for box in result.boxes.xyxy.tolist()]
                                 if len(result.boxes) else [])
                values = getattr(result.boxes, "conf", None)
                all_confs.append([float(v) for v in values.tolist()] if values is not None else
                                 [1.0] * len(all_boxes[-1]))
            segments = [(0, int(frame_count))]
        if not segments:
            segments = [(0, int(frame_count))]

        if _track_plan is None:
            tracks = build_tracks(all_boxes, all_confs, segments, int(width), int(height),
                                  max_gap=int(track_max_gap))
            sharpness = {key: value for track in tracks for key, value in _track_sharpness(images, track).items()}
            score_tracks(
                tracks, int(width), int(height), max_faces=int(max_faces_to_refine),
                min_face_height_px=float(min_face_height_px), min_visibility_ratio=float(min_visibility_ratio),
                clear_face_height_px=float(clear_face_height_px), skip_clear_faces=bool(skip_already_clear),
                fps=float(fps), sharpness=sharpness,
            )
            selected = sorted((track for track in tracks if track.selected), key=lambda t: (-t.score, t.track_id))
            state_by_id = {track.track_id: interpolate_track(track, int(smooth_window), int(size_smooth_window))
                           for track in selected}
        else:
            _, selected, state_by_id = _track_plan
            tracks = selected
        if not selected:
            reasons = "; ".join(track.reason for track in tracks[:6])
            raise ValueError(f"No eligible face track remains after importance filtering. {reasons}")

        if _progressive:
            windows = plan_progressive_windows(
                segments, float(fps), float(max_window_seconds), float(window_overlap_seconds)
            )
        else:
            windows = plan_windows(
                segments, float(fps), float(max_window_seconds), float(window_overlap_seconds)
            )
        groups = chunked(selected, min(9, int(faces_per_atlas)))
        preview = (images[..., :3] if _track_plan is None else images[:1, ..., :3]).clone()
        colour_by_id = {track.track_id: _COLOURS[index % len(_COLOURS)]
                        for index, track in enumerate(selected)}
        for track in selected:
            for index, box in enumerate(track.boxes[:len(preview)]):
                if box is not None:
                    _draw_box(preview, index, box, colour_by_id[track.track_id])

        atlas_jobs: list[torch.Tensor] = []
        transforms: list[dict[str, Any]] = []
        widths: list[int] = []
        heights: list[int] = []
        lengths: list[int] = []
        job_index = 0
        for window_index, window in enumerate(windows):
            source = (list(window["source"]) if _progressive else
                      list(range(int(window["start"]), int(window["end"]))))
            if _progressive:
                # Cell identity and position must stay fixed across a handoff chain.
                active_groups = [
                    list(group) if any(
                        track.detected[index] for track in group for index in source
                    ) else []
                    for group in groups
                ]
            else:
                active_groups = [
                    [track for track in group if any(track.detected[index] for index in source)]
                    for group in groups
                ]
            for group_index, group in enumerate(active_groups):
                if not group:
                    continue
                valid_count = len(source)
                padded_count = h3_padded_length(valid_count)
                padded_source = source + [source[-1]] * (padded_count - valid_count)
                rows, columns = _grid_for_faces(len(group))
                canvas = int(atlas_size)
                cell = max(64, (canvas // columns) // 8 * 8)
                margin_x = (canvas - cell * columns) // 2
                margin_y = (canvas - cell * rows) // 2
                atlas = torch.zeros(
                    (padded_count, canvas, canvas, 3), dtype=images.dtype,
                    device=images.device,
                )
                records = []
                for tile_index, track in enumerate(group):
                    row, column = divmod(tile_index, columns)
                    origin_x = margin_x + column * cell
                    origin_y = margin_y + row * cell
                    states, detected, track_weights = state_by_id[track.track_id]
                    crop_boxes, face_rects, record_detected, record_weights = [], [], [], []
                    for local_index, source_index in enumerate(padded_source):
                        cx, cy, face_w, face_h = states[source_index]
                        side = max(8.0, float(face_h) * float(crop_factor))
                        side = min(side, float(width), float(height))
                        x = min(max(float(cx) - side * 0.5, 0.0), max(0.0, width - side))
                        y = min(max(float(cy) - side * 0.5, 0.0), max(0.0, height - side))
                        crop_box = (x, y, side, side)
                        crop_boxes.append(crop_box)
                        tile = _affine_crop(images[source_index : source_index + 1], crop_box, cell, cell)[0]
                        atlas[local_index, origin_y : origin_y + cell,
                              origin_x : origin_x + cell] = tile[..., :3]
                        face_rects.append((
                            (float(cx) - float(face_w) * 0.5 - x) / side * cell,
                            (float(cy) - float(face_h) * 0.5 - y) / side * cell,
                            float(face_w) / side * cell,
                            float(face_h) / side * cell,
                        ))
                        is_valid = local_index < valid_count
                        record_detected.append(bool(detected[source_index]) if is_valid else False)
                        temporal = float(window["weights"][local_index]) if is_valid else 0.0
                        record_weights.append(float(track_weights[source_index]) * temporal if is_valid else 0.0)
                    records.append({
                        "track_id": int(track.track_id),
                        "score": float(track.score),
                        "boxes": crop_boxes,
                        "face_rect": face_rects,
                        "detected": record_detected,
                        "detections": [(track.boxes[i], track.confidences[i]) if found else None
                                       for i, found in zip(padded_source, record_detected, strict=True)],
                        "weights": record_weights,
                        "origin": (int(origin_x), int(origin_y)),
                    })

                # Fill unused cells with real motion. It is discarded after decode but is
                # friendlier to the video DiT than large empty quadrants.
                capacity = rows * columns
                last_x, last_y = records[-1]["origin"]
                for tile_index in range(len(records), capacity):
                    row, column = divmod(tile_index, columns)
                    ox, oy = margin_x + column * cell, margin_y + row * cell
                    atlas[:, oy : oy + cell, ox : ox + cell] = atlas[
                        :, last_y : last_y + cell, last_x : last_x + cell
                    ]
                for boundary in range(1, columns):
                    x = margin_x + boundary * cell
                    atlas[:, :, max(0, x - 2) : min(canvas, x + 2)] = 0.02
                for boundary in range(1, rows):
                    y = margin_y + boundary * cell
                    atlas[:, max(0, y - 2) : min(canvas, y + 2), :] = 0.02

                representative = []
                for local_index in range(padded_count):
                    height_px = min(record["boxes"][local_index][3] / float(crop_factor)
                                    for record in records)
                    representative.append((0.0, 0.0, height_px * float(crop_factor),
                                           height_px * float(crop_factor)))
                transform = {
                    "accelerated_version": 2 if _progressive else 1,
                    "job_index": int(job_index),
                    "window_index": int(window_index),
                    "group_index": int(group_index),
                    "boxes": representative,
                    "canvas": (canvas, canvas),
                    "src_size": (int(width), int(height)),
                    "frames": int(padded_count),
                    "valid_frames": int(valid_count),
                    "source": padded_source,
                    "source_frames": int(frame_count),
                    "segments": [(0, int(padded_count))],
                    "absent": [False] * padded_count,
                    "detected": [True] * padded_count,
                    "weights": [1.0] * padded_count,
                    "crop_factor": float(crop_factor),
                    "multi_face_tracks": records,
                    "atlas_cell": int(cell),
                    "atlas_layout": f"{rows}x{columns}",
                }
                if _progressive:
                    transform.update({
                        "progressive_handoff": True,
                        "shot_index": int(window["shot_index"]),
                        "chain_id": f"shot-{int(window['shot_index'])}-group-{int(group_index)}",
                        "handoff_context_frames": int(window["context_frames"]),
                        "new_frames": int(window["new_frames"]),
                        "new_start": int(window["new_start"]),
                        "new_end": int(window["new_end"]),
                    })
                atlas_jobs.append(atlas)
                transforms.append(transform)
                widths.append(canvas)
                heights.append(canvas)
                lengths.append(padded_count)
                job_index += 1

        if not atlas_jobs:
            raise ValueError("Planner produced no active atlas jobs")
        track_data = [
            {
                "track_id": track.track_id,
                "shot": track.shot_index,
                "selected": track.selected,
                "score": round(track.score, 4),
                "reason": track.reason,
                "metrics": {key: round(value, 4) for key, value in track.metrics.items()},
            }
            for track in sorted(tracks, key=lambda item: item.track_id)
        ]
        report_data = {
            "source": {"frames": int(frame_count), "fps": float(fps),
                       "width": int(width), "height": int(height)},
            "configuration": {
                "max_faces_to_refine": int(max_faces_to_refine),
                "faces_per_atlas": int(faces_per_atlas),
                "atlas_size": int(atlas_size),
                "max_window_seconds": float(max_window_seconds),
                "window_overlap_seconds": float(window_overlap_seconds),
                "crop_factor": float(crop_factor),
                "smooth_window": int(smooth_window),
                "size_smooth_window": int(size_smooth_window),
            },
            "tracks": track_data,
            "selected_track_ids": [track.track_id for track in selected],
            "windows": [{
                "start": int(window["start"]),
                "end": int(window["end"]),
                **({
                    "context_frames": int(window["context_frames"]),
                    "new_frames": int(window["new_frames"]),
                } if _progressive else {}),
            } for window in windows],
            "atlas_jobs": len(atlas_jobs),
            "serial_h3_passes": sum(
                1 for track in selected for window in windows
                if any(track.detected[index] for index in range(window["start"], window["end"]))
            ),
        }
        report_data["expected_pass_reduction"] = round(
            report_data["serial_h3_passes"] / len(atlas_jobs), 3
        )
        report = json.dumps(report_data, indent=2, sort_keys=True)
        print("[H3AcceleratedFaceJobs] " + report.replace("\n", "\n[H3AcceleratedFaceJobs] "))
        return (
            atlas_jobs, transforms, preview, report, widths, heights, lengths,
            len(atlas_jobs), len(selected),
        )


class H3ProgressiveFaceJobs(H3AcceleratedFaceJobs):
    """Plan causal atlas jobs whose next window consumes the prior latent tail."""

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        required = dict(inputs["required"])
        required.pop("max_window_seconds")
        required.pop("window_overlap_seconds")
        required["max_new_content_seconds"] = (
            "FLOAT", {"default": 4.0, "min": 1.0, "max": 15.0, "step": 0.25}
        )
        required["handoff_context_seconds"] = (
            "FLOAT", {"default": 0.2, "min": 0.2, "max": 3.0, "step": 0.05}
        )
        return {"required": required}

    DESCRIPTION = (
        "Select and pack faces, then create causal temporal jobs. The following job "
        "uses the preceding refined latent tail as a protected prefix."
    )

    def run(
        self, images, face_pick, fps, detector, confidence, max_faces_to_refine,
        faces_per_atlas, atlas_size, crop_factor, min_face_height_px,
        min_visibility_ratio, skip_already_clear, clear_face_height_px, track_max_gap,
        smooth_window, size_smooth_window, max_new_content_seconds,
        handoff_context_seconds,
    ):
        return super().run(
            images, face_pick, fps, detector, confidence, max_faces_to_refine,
            faces_per_atlas, atlas_size, max_new_content_seconds,
            handoff_context_seconds, crop_factor, min_face_height_px,
            min_visibility_ratio, skip_already_clear, clear_face_height_px,
            track_max_gap, smooth_window, size_smooth_window, _progressive=True,
        )


class H3AcceleratedMultiFaceDenoise:
    """Build one spatial-temporal denoise mask for every mapped atlas job."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "av_latent": ("LATENT",),
                "transform": ("H3FACEXFORM",),
                "denoise_multiplier_small_face": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "denoise_multiplier_large_face": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "face_px_small": ("FLOAT", {"default": 30.0, "min": 4.0, "max": 400.0, "step": 1.0}),
                "face_px_large": ("FLOAT", {"default": 120.0, "min": 8.0, "max": 800.0, "step": 1.0}),
                "gamma": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0, "step": 0.1}),
                "smooth_frames": ("INT", {"default": 9, "min": 1, "max": 61, "step": 2}),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING", "MODEL")
    RETURN_NAMES = ("av_latent", "report", "model")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine/Accelerated"
    DESCRIPTION = "Apply independent denoise strengths to every face cell in one H3 pass."

    def run(
        self, model, av_latent, transform, denoise_multiplier_small_face,
        denoise_multiplier_large_face, face_px_small, face_px_large, gamma,
        smooth_frames,
    ):
        patched, note = _mask_via_sampler_only(model)
        patched, renote = _renoised_inpaint(patched)
        note += "\n" + renote
        samples = av_latent.get("samples")
        if samples is None or not (
            isinstance(samples, comfy.nested_tensor.NestedTensor)
            or getattr(samples, "is_nested", False)
        ):
            raise ValueError("Expected a MiniMax H3 joint AV latent (NestedTensor).")
        members = list(samples.unbind())
        video = members[0]
        latent_t, latent_h, latent_w = (int(value) for value in video.shape[-3:])
        records = transform.get("multi_face_tracks") or []
        if not records:
            raise ValueError("Transform contains no accelerated face records")
        lo, hi = float(face_px_small), float(face_px_large)
        if hi <= lo:
            raise ValueError("face_px_large must be greater than face_px_small")
        crop_factor = max(float(transform.get("crop_factor", 2.5)), 1e-6)

        import torch.nn.functional as functional

        curves, descriptions = [], []
        for index, record in enumerate(records):
            face_heights = np.asarray(
                [float(box[3]) / crop_factor for box in record["boxes"]], dtype=np.float64
            )
            position = np.clip((face_heights - lo) / (hi - lo), 0.0, 1.0) ** float(gamma)
            strength = float(denoise_multiplier_small_face) + (
                float(denoise_multiplier_large_face) - float(denoise_multiplier_small_face)
            ) * position
            # The source detector weights suppress H3 changes when a face is occluded.
            visibility = np.asarray(record.get("detected") or [True] * len(strength), dtype=np.float64)
            strength = _smooth(strength, int(smooth_frames), "gaussian")
            visibility = _smooth(visibility, int(smooth_frames), "gaussian")
            strength = np.clip(strength * visibility, 0.0, 1.0)
            curves.append(strength)
            descriptions.append(
                f"track {record.get('track_id', index)}: face {face_heights.min():.1f}-"
                f"{face_heights.max():.1f}px, multiplier {strength.min():.2f}-{strength.max():.2f}"
            )
        temporal = torch.from_numpy(np.stack(curves)).float().unsqueeze(1)
        temporal = functional.interpolate(
            temporal, size=latent_t, mode="linear", align_corners=True
        ).squeeze(1)
        mask = torch.zeros(
            (1, 1, latent_t, latent_h, latent_w), device=video.device, dtype=torch.float32
        )
        canvas_w, canvas_h = transform["canvas"]
        cell = int(transform["atlas_cell"])
        for index, record in enumerate(records):
            origin_x, origin_y = record["origin"]
            x0 = int(round(float(origin_x) / canvas_w * latent_w))
            x1 = int(round(float(origin_x + cell) / canvas_w * latent_w))
            y0 = int(round(float(origin_y) / canvas_h * latent_h))
            y1 = int(round(float(origin_y + cell) / canvas_h * latent_h))
            mask[0, 0, :, y0:y1, x0:x1] = temporal[index].to(mask.device).view(-1, 1, 1)
        mask = mask.expand(video.shape[0], video.shape[1], -1, -1, -1).contiguous()
        previous = av_latent.get("noise_mask")
        if previous is not None and (
            isinstance(previous, comfy.nested_tensor.NestedTensor)
            or getattr(previous, "is_nested", False)
        ):
            old = list(previous.unbind())
            old[0] = mask.to(old[0].dtype)
            noise_mask = comfy.nested_tensor.NestedTensor(tuple(old))
        else:
            audio_zero = torch.zeros_like(members[1]) if len(members) > 1 else None
            noise_mask = comfy.nested_tensor.NestedTensor(
                (mask.to(video.dtype),) + ((audio_zero,) if audio_zero is not None else ())
            )
        output = dict(av_latent)
        output["noise_mask"] = noise_mask
        report = "accelerated atlas denoise\n  " + "\n  ".join(descriptions) + f"\n{note}"
        return output, report, patched


def _h3_video_latent_frames(pixel_frames: int) -> int:
    """MiniMax H3 VAE temporal shape for a legal 17k+5 pixel timeline."""

    pixel_frames = max(5, int(pixel_frames))
    return 2 if pixel_frames <= 5 else ((pixel_frames - 5) // 17) * 5 + 2


class H3ProgressivePromptAndLatents:
    """Encode one face-refine prompt once and create all mapped H3 AV latents."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "widths": ("INT", {"forceInput": True}),
                "heights": ("INT", {"forceInput": True}),
                "frame_counts": ("INT", {"forceInput": True}),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("conditioning", "av_latents", "report")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine/Accelerated"
    DESCRIPTION = (
        "Text-only conditioning for face refinement. It encodes the shared prompt once "
        "and emits one correctly sized joint AV latent per progressive atlas job."
    )

    def run(self, clip, prompt, widths, heights, frame_counts):
        import comfy.model_management as mm

        clip = _scalar(clip)
        prompt = str(_scalar(prompt))
        count = max(len(widths), len(heights), len(frame_counts))
        if any(len(values) not in (1, count) for values in (widths, heights, frame_counts)):
            raise ValueError(
                "Progressive prompt input mismatch: widths, heights and frame counts must "
                "either be scalar or have the same list length"
            )

        tokens = clip.tokenize(prompt, minimax_ref_items=[])
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        conditions, latents = [], []
        for index in range(count):
            width = int(widths[index] if len(widths) > 1 else widths[0])
            height = int(heights[index] if len(heights) > 1 else heights[0])
            frames = int(frame_counts[index] if len(frame_counts) > 1 else frame_counts[0])
            if frames < 5 or frames % 17 != 5:
                raise ValueError(f"H3 frame count must be 17k+5, received {frames}")
            video_t = _h3_video_latent_frames(frames)
            audio_t = round(frames / 24.0 * 40.0)
            video = torch.zeros(
                (1, 24, video_t, height // 16, width // 16),
                device=mm.intermediate_device(),
            )
            audio = torch.zeros(
                (1, 32, 2, audio_t), device=mm.intermediate_device()
            )
            latents.append({
                "samples": comfy.nested_tensor.NestedTensor((video, audio))
            })
            conditions.append(conditioning)
        report = f"encoded one shared prompt and created {count} H3 joint AV latent(s)"
        print("[H3ProgressivePromptAndLatents] " + report)
        return conditions, latents, report


class H3ProgressiveLatentSampler:
    """Sample atlas jobs in order and carry a protected refined latent prefix."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guiders": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent_images": ("LATENT",),
                "transforms": ("H3FACEXFORM",),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("sampled_latents", "handoff_report")
    OUTPUT_IS_LIST = (True, False)
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine/Accelerated"
    DESCRIPTION = (
        "Sequential sampler for progressive jobs. It copies the preceding refined video "
        "latent tail into the next job and sets its denoise mask to zero at every step."
    )

    def run(self, noise, guiders, sampler, sigmas, latent_images, transforms):
        import comfy.model_management as mm
        import comfy.sample
        import comfy.utils

        noises = noise
        samplers = sampler
        if len(latent_images) != len(transforms):
            raise ValueError(
                f"Progressive input mismatch: {len(latent_images)} latents and "
                f"{len(transforms)} transforms"
            )
        if len(guiders) not in (1, len(latent_images)):
            raise ValueError(
                f"Progressive input mismatch: {len(guiders)} guiders for "
                f"{len(latent_images)} jobs"
            )
        if len(sigmas) not in (1, len(latent_images)):
            raise ValueError(
                f"Progressive input mismatch: {len(sigmas)} sigma schedules for "
                f"{len(latent_images)} jobs"
            )

        order = sorted(range(len(transforms)), key=lambda i: int(transforms[i]["job_index"]))
        previous_by_chain: dict[str, torch.Tensor] = {}
        results_by_index: dict[int, dict[str, Any]] = {}
        report_lines = []

        for sequence_index, input_index in enumerate(order):
            mm.throw_exception_if_processing_interrupted()
            transform = transforms[input_index]
            latent = dict(latent_images[input_index])
            samples = latent.get("samples")
            if samples is None or not (
                isinstance(samples, comfy.nested_tensor.NestedTensor)
                or getattr(samples, "is_nested", False)
            ):
                raise ValueError("Expected MiniMax H3 joint AV latents for progressive sampling")

            members = list(samples.unbind())
            chain_id = str(transform.get("chain_id", "default"))
            context_frames = int(transform.get("handoff_context_frames", 0))
            carried_latent_frames = 0
            previous = previous_by_chain.get(chain_id)
            if context_frames:
                if previous is None:
                    raise ValueError(
                        f"Job {transform.get('job_index')} requests a handoff but chain "
                        f"{chain_id!r} has no preceding sampled latent"
                    )
                carried_latent_frames = _h3_video_latent_frames(context_frames)
                carried_latent_frames = min(
                    carried_latent_frames, int(previous.shape[-3]), int(members[0].shape[-3])
                )
                video = members[0].clone()
                video[..., :carried_latent_frames, :, :] = previous[
                    ..., -carried_latent_frames:, :, :
                ].to(video.device, video.dtype)
                members[0] = video
                latent["samples"] = comfy.nested_tensor.NestedTensor(tuple(members))

                mask = latent.get("noise_mask")
                if mask is None or not (
                    isinstance(mask, comfy.nested_tensor.NestedTensor)
                    or getattr(mask, "is_nested", False)
                ):
                    raise ValueError(
                        "Progressive handoff needs H3AcceleratedMultiFaceDenoise before the sampler"
                    )
                mask_members = list(mask.unbind())
                video_mask = mask_members[0].clone()
                video_mask[..., :carried_latent_frames, :, :] = 0.0
                mask_members[0] = video_mask
                latent["noise_mask"] = comfy.nested_tensor.NestedTensor(tuple(mask_members))

            guider = guiders[input_index] if len(guiders) > 1 else guiders[0]
            sigma_values = sigmas[input_index] if len(sigmas) > 1 else sigmas[0]
            noise_object = noises[input_index] if len(noises) > 1 else noises[0]
            sampler_object = samplers[input_index] if len(samplers) > 1 else samplers[0]

            latent_samples = comfy.sample.fix_empty_latent_channels(
                guider.model_patcher,
                latent["samples"],
                latent.get("downscale_ratio_spacial", None),
                latent.get("downscale_ratio_temporal", None),
            )
            latent["samples"] = latent_samples
            sampled = guider.sample(
                noise_object.generate_noise(latent),
                latent_samples,
                sampler_object,
                sigma_values,
                denoise_mask=latent.get("noise_mask"),
                callback=None,
                disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
                seed=noise_object.seed,
            ).to(mm.intermediate_device())

            result = dict(latent)
            result.pop("downscale_ratio_spacial", None)
            result.pop("downscale_ratio_temporal", None)
            result["samples"] = sampled
            sampled_video = list(sampled.unbind())[0]
            previous_by_chain[chain_id] = sampled_video.detach().clone()
            results_by_index[input_index] = result
            report_lines.append(
                f"job {transform.get('job_index', sequence_index)} chain={chain_id} "
                f"context={context_frames} pixel/{carried_latent_frames} latent frames "
                f"new={int(transform.get('new_frames', transform.get('valid_frames', 0)))}"
            )

        results = [results_by_index[index] for index in range(len(latent_images))]
        report = (
            f"progressive latent handoff sampled {len(results)} job(s)\n  "
            + "\n  ".join(report_lines)
        )
        print("[H3ProgressiveLatentSampler] " + report.replace("\n", "\n[H3ProgressiveLatentSampler] "))
        return results, report


class H3AcceleratedFaceMerge:
    """Collect mapped atlas outputs and composite every track into the source."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_images": ("IMAGE",),
                "refined_atlases": ("IMAGE",),
                "transforms": ("H3FACEXFORM",),
                "paste_region": (["face_only", "face_ellipse", "full_crop"], {"default": "face_only"}),
                "mask_dilation": ("INT", {"default": 12, "min": 0, "max": 128, "step": 2}),
                "feather": ("INT", {"default": 6, "min": 0, "max": 64, "step": 2}),
                "colour_match": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "blend": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05}),
                "undetected_frames": (["fade_out", "skip", "composite_anyway"], {"default": "fade_out"}),
            }
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine/Accelerated"
    DESCRIPTION = "Merge all mapped temporal-window and face-atlas jobs into one clip."

    def run(
        self, base_images, refined_atlases, transforms, paste_region, mask_dilation,
        feather, colour_match, blend, undetected_frames,
    ):
        base = _scalar(base_images)
        paste_region = _scalar(paste_region)
        mask_dilation = int(_scalar(mask_dilation))
        feather = int(_scalar(feather))
        colour_match = float(_scalar(colour_match))
        blend = float(_scalar(blend))
        undetected_frames = _scalar(undetected_frames)
        if len(refined_atlases) != len(transforms):
            raise ValueError(
                f"Mapped output mismatch: {len(refined_atlases)} atlases, {len(transforms)} transforms"
            )
        output = base[..., :3].clone()
        contributions = 0
        for atlas, transform in zip(refined_atlases, transforms):
            valid = int(transform.get("valid_frames", transform["frames"]))
            cell = int(transform["atlas_cell"])
            for record in transform.get("multi_face_tracks") or []:
                origin_x, origin_y = record["origin"]
                tile = atlas[:valid, origin_y : origin_y + cell,
                             origin_x : origin_x + cell, :3]
                single = {
                    "boxes": record["boxes"][:valid],
                    "canvas": (cell, cell),
                    "src_size": transform["src_size"],
                    "frames": valid,
                    "source": transform["source"][:valid],
                    "source_frames": transform["source_frames"],
                    "segments": [(0, valid)],
                    "absent": [not value for value in record["detected"][:valid]],
                    "detected": record["detected"][:valid],
                    "weights": record["weights"][:valid],
                    "face_rect": record["face_rect"][:valid],
                    "crop_factor": transform["crop_factor"],
                }
                # Stitch against the immutable source, then add this weighted delta.
                # Window weights are globally normalized, so overlap sums to one.
                contribution = H3FaceStitch().run(
                    base, tile, single, paste_region, mask_dilation, feather,
                    colour_match, blend, undetected_frames,
                )[0]
                output.add_(contribution - base[..., :3])
                contributions += 1
                del contribution
        output.clamp_(0.0, 1.0)
        report = (
            f"merged {len(refined_atlases)} atlas job(s), {contributions} face-track "
            f"contribution(s), {base.shape[0]} source frames"
        )
        print("[H3AcceleratedFaceMerge] " + report)
        return output, report


NODE_CLASS_MAPPINGS = {
    "H3AcceleratedFaceJobs": H3AcceleratedFaceJobs,
    "H3ProgressiveFaceJobs": H3ProgressiveFaceJobs,
    "H3AcceleratedMultiFaceDenoise": H3AcceleratedMultiFaceDenoise,
    "H3ProgressivePromptAndLatents": H3ProgressivePromptAndLatents,
    "H3ProgressiveLatentSampler": H3ProgressiveLatentSampler,
    "H3AcceleratedFaceMerge": H3AcceleratedFaceMerge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3AcceleratedFaceJobs": "H3 FaceRefine Accelerated · Plan Atlas Jobs",
    "H3ProgressiveFaceJobs": "H3 FaceRefine Accelerated · Progressive Jobs",
    "H3AcceleratedMultiFaceDenoise": "H3 FaceRefine Accelerated · Atlas Denoise",
    "H3ProgressivePromptAndLatents": "H3 FaceRefine Accelerated · Shared Prompt + Latents",
    "H3ProgressiveLatentSampler": "H3 FaceRefine Accelerated · Progressive Latent Sampler",
    "H3AcceleratedFaceMerge": "H3 FaceRefine Accelerated · Merge Jobs",
}
