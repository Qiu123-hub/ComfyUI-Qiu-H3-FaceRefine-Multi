"""Track confirmed identities in the second pass and expose only real face detections."""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache

import comfy.model_management as mm
import cv2
import numpy as np
import torch

from .nodes import _load_detector, _segments, _to_bgr_u8
from .scheduler import _state
from .source_face_projection import (
    CATEGORY, SOURCE_ROLES, ProjectedFaceJobs, detect_face_regions, face_match_cost, gray_frame,
    motion_coordinates, projected_boxes, same_box, scaled_box, unique_detections, unique_face_matches,
)


TRACKS = "QIU_H3_CONFIRMED_TARGET_FACE_TRACKS"
COLORS = ((0, 159, 255), (255, 174, 49), (74, 232, 241), (132, 226, 95), (196, 87, 237), (160, 196, 255))


class FaceSelectFrameRate:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "AUDIO", "H3FACEPICK", "VHS_VIDEOINFO")
    RETURN_NAMES = ("images", "audio", "face_pick", "video_info")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "audio": ("AUDIO",), "face_pick": ("H3FACEPICK",),
                             "input_fps": ("FLOAT", {"forceInput": True}),
                             "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0,
                                                       "tooltip": "按时间重采样画面及检测框，音频保留原来的速度。"})}}

    def run(self, images, audio, face_pick, input_fps, frame_rate):
        if input_fps <= 0 or frame_rate <= 0:
            raise ValueError("视频加载节点必须输出大于零的帧率。")
        count, height, width = images.shape[:3]
        if count != face_pick["frames"]:
            raise ValueError("视频画面和人脸检测必须来自同一个上传节点。")
        if abs(input_fps - frame_rate) > 1e-6:
            target_count = max(1, round(count * frame_rate / input_fps))
            indices = np.floor(np.arange(target_count) * (input_fps / frame_rate) + .5).clip(0, count - 1).astype(int)
            images = images.index_select(0, torch.as_tensor(indices, device=images.device))
            cuts = np.searchsorted(indices, [start for start, _ in face_pick["segments"] if start]).tolist()
            face_pick = dict(face_pick, frames=target_count, boxes=[face_pick["boxes"][i] for i in indices],
                             confs=[face_pick["confs"][i] for i in indices],
                             segments=_segments(target_count, cuts), picks=[])
            count = target_count
        info = {"loaded_fps": frame_rate, "loaded_frame_count": count, "loaded_duration": count / frame_rate,
                "loaded_width": width, "loaded_height": height}
        return images, audio, face_pick, info


def appearance(frame, box):
    """Describe the hair and nearby face area in the same generated clip."""
    cx, cy, w, h = _state(box)
    left = max(0, int(cx - .82 * w))
    right = min(frame.shape[1], int(cx + .82 * w))
    top = max(0, int(cy - .96 * h))
    bottom = min(frame.shape[0], int(cy + .55 * h))
    if right <= left or bottom <= top:
        return np.zeros((12, 8), dtype=np.float32)
    crop = cv2.resize(frame[top:bottom, left:right], (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, None, alpha=1, norm_type=cv2.NORM_L1)


def assign_retry(frame, priors, profiles, occupied, model):
    narrow = detect_face_regions(frame, priors.values(), model, 512, .09, radius_ratio=1.03)
    wide = detect_face_regions(frame, priors.values(), model, 640, .09, radius_ratio=1.9)
    # A weak box needs corroboration by a second crop of the very same frame.
    candidates = [(box, score) for box, score in (*narrow, *wide)
                  if not any(same_box(box, taken) for taken in occupied) and
                  (score >= .18 or (any(same_box(box, other) for other, _ in narrow)
                                    and any(same_box(box, other) for other, _ in wide)))]
    verified = unique_detections(candidates)
    if not verified:
        return {}
    appearances = [appearance(frame, box) for box, _ in verified]
    cost = np.full((len(priors), len(verified)), 100.)
    for row, (role, prior) in enumerate(priors.items()):
        for col, ((box, confidence), colors) in enumerate(zip(verified, appearances, strict=True)):
            geometry = face_match_cost(prior, box, confidence)
            discrepancy = min(cv2.compareHist(colors, anchor, cv2.HISTCMP_BHATTACHARYYA)
                              for anchor in profiles[role])
            if geometry < .99 and discrepancy <= .67:
                cost[row, col] = geometry + .38 * discrepancy
    return unique_face_matches(priors, verified, cost)


def complete_tracks(target, source_size, source_roles, frames, segments, confirmed, fps):
    """Revisit remaining misses with forward and backward same-shot anchors."""
    if not confirmed or not source_roles.get("detector"):
        return defaultdict(set)
    _, height, width, _ = target.shape
    source_width, source_height = source_size
    factor = min(1., 896 / max(width, height))
    size = max(16, round(width * factor)), max(16, round(height * factor))
    sx, sy = size[0] / width, size[1] / height
    eligible = {role: {i: np.asarray(scaled_box(boxes[original], width / source_width, height / source_height))
                       for i, original in enumerate(frames) if original in boxes}
                for role, boxes in source_roles["roles"].items()}
    extra = defaultdict(set)
    search = defaultdict(dict)
    horizon = max(3, round(.65 * fps))
    for start, stop in segments:
        for role, detections in confirmed.items():
            anchors = sorted(i for i in detections if start <= i < stop)
            if not anchors:
                continue
            for frame, prior in eligible[role].items():
                if not start <= frame < stop or frame in detections:
                    continue
                split = bisect_left(anchors, frame)
                close = [i for i in anchors[max(0, split - 1):split + 1] if abs(i - frame) <= horizon]
                if close:
                    search[frame][role] = (prior, close)
    if not search:
        return extra

    @lru_cache(maxsize=12)
    def gray(index):
        return gray_frame(target[index], size)

    @lru_cache(maxsize=24)
    def anchor_appearance(role, index):
        return appearance(_to_bgr_u8(target[index]), confirmed[role][index])

    model = _load_detector(source_roles["detector"])
    for frame, pending in sorted(search.items()):
        mm.throw_exception_if_processing_interrupted()
        guides, profiles = {}, {}
        for role, (prior, anchors) in pending.items():
            estimates = []
            for index in anchors:
                anchor = confirmed[role][index]
                flow = projected_boxes(gray(index), gray(frame), {role: scaled_box(anchor, sx, sy)})
                guess = (scaled_box(flow[role], 1 / sx, 1 / sy) if role in flow
                         else prior + (np.asarray(anchor) - eligible[role][index]))
                if face_match_cost(prior, guess, 1.) < .75:
                    estimates.append(guess)
            guides[role] = np.median(estimates, axis=0) if estimates else prior
            profiles[role] = [anchor_appearance(role, i) for i in anchors]
        occupied = [boxes[frame] for boxes in confirmed.values() if frame in boxes]
        found = assign_retry(_to_bgr_u8(target[frame]), guides, profiles, occupied, model)
        for role, box in found.items():
            if face_match_cost(eligible[role][frame], box, 1.) < .99:
                confirmed[role][frame] = box
                extra[role].add(frame)
    return extra


def tracks_preview(images, confirmed):
    count = min(6, len(images))
    first_hits = sorted({min(frames) for frames in confirmed.values() if frames})
    samples = [int(i) for i in np.linspace(0, len(images) - 1, count)]
    prioritized = list(dict.fromkeys(first_hits + samples))
    indices = sorted(prioritized[:count])
    width = 352
    height = max(24, round(width * images.shape[1] / images.shape[2]))
    panels = []
    for i in indices:
        color = _to_bgr_u8(images[i])
        src_h, src_w = color.shape[:2]
        panel = cv2.resize(color, (width, height), interpolation=cv2.INTER_AREA)
        for role, frames in confirmed.items():
            if i not in frames:
                continue
            x0, y0, x1, y1 = [round(v) for v in scaled_box(frames[i], width / src_w, height / src_h)]
            outline = COLORS[(role - 1) % len(COLORS)]
            cv2.rectangle(panel, (x0, y0), (x1, y1), outline, 2)
            cv2.putText(panel, f'P{role}', (x0, max(11, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, .43, outline, 1)
        cv2.putText(panel, f'Frame {i}', (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        panels.append(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    while len(panels) % 3:
        panels.append(np.zeros((height, width, 3), dtype=np.uint8))
    sheet = np.concatenate([np.concatenate(panels[i:i + 3], axis=1) for i in range(0, len(panels), 3)])
    return torch.from_numpy(sheet).float().div_(255).unsqueeze(0)


class TargetFaceTracker:
    CATEGORY = CATEGORY
    RETURN_TYPES = (TRACKS, "STRING", "IMAGE")
    RETURN_NAMES = ("target_tracks", "report", "preview")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "original_images": ("IMAGE",), "source_roles": (SOURCE_ROLES,),
                             "target_info": ("VHS_VIDEOINFO",)}}

    def run(self, images, original_images, source_roles, target_info):
        fps = float(target_info["loaded_fps"])
        report = "没有确认的原片角色，保留二采画面。"
        indices, segments, confirmed = [], [], {}
        if source_roles["roles"]:
            indices, segments, confirmed, _, _ = motion_coordinates(
                original_images, images, source_roles, fps, require_frame_detection=True,
            )
            source_size = (original_images.shape[2], original_images.shape[1])
            extra = complete_tracks(images, source_size, source_roles, indices, segments, confirmed, fps)
            lines = []
            for role in source_roles["expected"]:
                available = source_roles["roles"].get(role, {})
                total = sum(i in available for i in indices)
                lines.append(f"Picture {role} · 逐帧实检 {len(confirmed.get(role, {}))}/{total} 帧"
                             f"，双向复核追加 {len(extra.get(role, ()))} 帧")
            report = "\n".join(lines)
        print("[QiuH3TargetFaceTracker] " + report.replace("\n", " | "))
        packet = dict(indices=indices, segments=segments, confirmed=confirmed, report=report, fps=fps,
                      source_roles=source_roles, target_shape=tuple(images.shape[:3]))
        return packet, report, tracks_preview(images, confirmed)


class TrackedFaceJobs(ProjectedFaceJobs):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()["required"]
        inputs.pop("source_roles")
        inputs.pop("target_info")
        return {"required": {**inputs, "target_tracks": (TRACKS,)}}

    def run(self, images, original_images, target_tracks, atlas_size, crop_factor, smooth_window,
            size_smooth_window, max_new_content_seconds, handoff_context_seconds):
        packet = target_tracks
        if packet["target_shape"] != tuple(images.shape[:3]):
            raise ValueError("跟踪节点和三采裁脸节点须连接同一份二采视频。")
        return self.pack_jobs(images, original_images, packet["source_roles"], packet["fps"], packet["indices"],
                              packet["segments"], packet["confirmed"], packet["report"], atlas_size, crop_factor,
                              smooth_window, size_smooth_window, max_new_content_seconds, handoff_context_seconds)
