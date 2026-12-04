"""Use native SAM 3.1 track masks as search guides for independently detected faces."""

from bisect import bisect_left
from collections import defaultdict
from math import ceil, floor

import comfy.model_management as mm
import cv2
import numpy as np
import torch

from .face_tracking import TRACKS, appearance, assign_retry, tracks_preview
from .nodes import _load_detector, _to_bgr_u8
from .scheduler import _state
from .source_face_projection import CATEGORY, face_match_cost, scaled_box


def sam_windows(priors, confirmed, segments, fps):
    """Group missing role-frames by nearest real anchor and direction within the shot."""
    jobs = defaultdict(lambda: defaultdict(set))
    horizon = min(23, max(2, round(.65 * fps)))
    for start, stop in segments:
        for role, boxes in confirmed.items():
            anchors = sorted(i for i in boxes if start <= i < stop)
            if not anchors:
                continue
            for frame in priors[role]:
                if frame in boxes or not start <= frame < stop:
                    continue
                at = bisect_left(anchors, frame)
                anchor = min(anchors[max(0, at - 1):at + 1], key=lambda i: abs(i - frame))
                if abs(anchor - frame) <= horizon:
                    jobs[anchor, 1 if frame > anchor else -1][role].add(frame)
    return jobs


def seed_window(images, indices, seeds, projected):
    """Crop both frame and seed masks identically, so SAM sees more detail on small faces."""
    height, width = images.shape[1:3]
    boxes = [_state(box) for box in [*seeds, *projected]]
    left = max(0, floor(min(x - 1.25 * w for x, _, w, _ in boxes)))
    top = max(0, floor(min(y - 1.25 * h for _, y, _, h in boxes)))
    right = min(width, ceil(max(x + 1.25 * w for x, _, w, _ in boxes)))
    bottom = min(height, ceil(max(y + 1.25 * h for _, y, _, h in boxes)))
    if min(right - left, bottom - top) < 8:
        return None
    region = images[:, top:bottom, left:right, :3]
    frames = torch.stack([region[idx] for idx in indices])
    masks = np.zeros((len(seeds), bottom - top, right - left), dtype=np.uint8)
    for slot, seed in enumerate(seeds):
        cx, cy, w, h = _state(seed)
        cv2.ellipse(masks[slot], (round(cx - left), round(cy - top)),
                    (max(2, round(.47 * w)), max(2, round(.48 * h))), 0, 0, 360, 1, -1)
    return (left, top, right, bottom), frames, torch.from_numpy(masks).float()


def track_mask_box(mask, region):
    y, x = np.nonzero(mask)
    if len(x) < 16:
        return None
    left, top, right, bottom = region
    sx, sy = (right - left) / mask.shape[1], (bottom - top) / mask.shape[0]
    # Percentiles keep stray mask pixels from jumping the search to a neighbour.
    x0, x1 = np.percentile(x, [3, 97])
    y0, y1 = np.percentile(y, [3, 97])
    return left + x0 * sx, top + y0 * sy, left + (x1 + 1) * sx, top + (y1 + 1) * sy


def mask_guide(seed, first, current):
    cx, cy, w, h = _state(seed)
    x0, y0, w0, h0 = _state(first)
    x1, y1, w1, h1 = _state(current)
    if not (.55 <= w1 / w0 <= 1.75 and .55 <= h1 / h0 <= 1.75):
        return None
    # Carry relative motion from the mask while keeping the detector's face size.
    x, y = cx + x1 - x0, cy + y1 - y0
    w, h = w * np.clip(w1 / w0, .70, 1.4), h * np.clip(h1 / h0, .70, 1.4)
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def native_sam_track(frames, masks, model):
    from comfy_extras.nodes_sam3 import SAM3_VideoTrack

    return SAM3_VideoTrack.execute(images=frames, model=model, initial_mask=masks,
                                   max_objects=len(masks)).result[0]


def sam_proposals(images, priors, confirmed, windows, model):
    from comfy.ldm.sam3.tracker import unpack_masks

    guides = defaultdict(dict)
    for (anchor, direction), roles in sorted(windows.items()):
        mm.throw_exception_if_processing_interrupted()
        endpoint = (max if direction > 0 else min)(i for group in roles.values() for i in group)
        indices = list(range(anchor, endpoint + direction, direction))
        ordered = sorted(roles)
        seeds = [confirmed[p][anchor] for p in ordered]
        projected = [priors[p][i] for p in ordered for i in roles[p]]
        data = seed_window(images, indices, seeds, projected)
        if data is None:
            continue
        region, frames, masks = data
        result = native_sam_track(frames, masks, model)
        packed = result.get("packed_masks")
        if packed is None:
            continue
        if packed.shape[:2] != (len(indices), len(ordered)):
            raise ValueError("SAM 3.1 返回的人脸轨迹数量和初始化框不一致。")
        first = unpack_masks(packed[0]).cpu().numpy()
        for slot, role in enumerate(ordered):
            start_box = track_mask_box(first[slot], region)
            if start_box is None or face_match_cost(seeds[slot], start_box, 1.) >= .99:
                continue
            for index in sorted(roles[role]):
                mask = unpack_masks(packed[abs(index - anchor), slot]).cpu().numpy()
                box = track_mask_box(mask, region)
                if box is None:
                    continue
                guess = mask_guide(seeds[slot], start_box, box)
                if guess is not None and face_match_cost(priors[role][index], guess, 1.) < .99:
                    guides[index][role] = (guess, anchor)
    return guides


def projected_source_boxes(images, original_images, packet):
    sx, sy = images.shape[2] / original_images.shape[2], images.shape[1] / original_images.shape[1]
    return {role: {i: scaled_box(boxes[n], sx, sy) for i, n in enumerate(packet["indices"]) if n in boxes}
            for role, boxes in packet["source_roles"]["roles"].items()}


class SAM31FaceRecovery:
    CATEGORY = CATEGORY
    RETURN_TYPES = (TRACKS, "STRING", "IMAGE")
    RETURN_NAMES = ("target_tracks", "report", "preview")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "original_images": ("IMAGE",),
                             "target_tracks": (TRACKS,), "sam_model": ("MODEL", {"lazy": True})}}

    def check_lazy_status(self, images, original_images, target_tracks, sam_model=None):
        if sam_model is not None:
            return []
        priors = projected_source_boxes(images, original_images, target_tracks)
        needed = sam_windows(priors, target_tracks["confirmed"], target_tracks["segments"], target_tracks["fps"])
        return ["sam_model"] if needed else []

    def run(self, images, original_images, target_tracks, sam_model=None):
        packet = target_tracks
        if tuple(images.shape[:3]) != packet["target_shape"]:
            raise ValueError("SAM 3.1 节点请接同一份二采视频。")
        source = packet["source_roles"]
        priors = projected_source_boxes(images, original_images, packet)
        confirmed = {role: dict(boxes) for role, boxes in packet["confirmed"].items()}
        windows = sam_windows(priors, confirmed, packet["segments"], packet["fps"])
        added = defaultdict(int)
        if windows:
            diffusion = getattr(getattr(sam_model, "model", None), "diffusion_model", None)
            tracker = getattr(diffusion, "tracker", None)
            if not hasattr(tracker, "track_video_with_detection"):
                raise ValueError("请选择原生 SAM 3.1 Multiplex 权重。")
            guides = sam_proposals(images, priors, confirmed, windows, sam_model)
            if guides:
                detector = _load_detector(source["detector"])
                for frame, group in sorted(guides.items()):
                    mm.throw_exception_if_processing_interrupted()
                    boxes = {p: box for p, (box, _) in group.items()}
                    profiles = {p: [appearance(_to_bgr_u8(images[i]), confirmed[p][i])] for p, (_, i) in group.items()}
                    occupied = [detected[frame] for detected in confirmed.values() if frame in detected]
                    found = assign_retry(_to_bgr_u8(images[frame]), boxes, profiles, occupied, detector)
                    for role, box in found.items():
                        if face_match_cost(priors[role][frame], box, 1.) < .99:
                            confirmed[role][frame] = box
                            added[role] += 1

        report = packet["report"]
        if windows:
            additions = [f"Picture {p} · SAM 3.1 引导实检新增 {added[p]} 帧 · 最终 {len(confirmed.get(p, {}))}/{len(priors[p])} 帧"
                         for p in sorted(priors) if any(p in job for job in windows.values())]
            report += "\n" + "\n".join(additions)
        else:
            report += "\n当前没有可用已确认脸框引导的漏检帧。"
        print("[QiuH3SAM31FaceRecovery] " + report.replace("\n", " | "))
        return dict(packet, confirmed=confirmed, report=report), report, tracks_preview(images, confirmed)
