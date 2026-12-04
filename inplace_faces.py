"""Mask the stage-two H3 latent in its original coordinates and composite the faces."""

import torch
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy.nested_tensor import NestedTensor
import comfy.model_management as mm

from .nodes import _detector_list, _load_detector, _mask_via_sampler_only, _renoised_inpaint, _to_bgr_u8


CATEGORY = "Qiu/H3 FaceRefine"
MASK_KIND = "QIU_H3_FACE_REGIONS"


def ellipse_patch(box, width, height, device):
    """Return a clipped bounding rectangle and a feathered mask in its own pixels."""
    left, top, right, bottom = box
    x0, y0 = max(0, int(left)), max(0, int(top))
    x1, y1 = min(width, int(right + 1)), min(height, int(bottom + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    cx, cy = (right + left) / 2, (bottom + top) / 2
    rx, ry = max((right - left) / 2, 0.5), max((bottom - top) / 2, 0.5)
    xx = (torch.arange(x0, x1, device=device, dtype=torch.float32) + .5 - cx) / rx
    yy = (torch.arange(y0, y1, device=device, dtype=torch.float32) + .5 - cy) / ry
    distance = (yy[:, None].square() + xx.square()).sqrt()
    alpha = ((1.0 - distance) / 0.24).clamp(0.0, 1.0)
    alpha = alpha.square() * (3.0 - 2.0 * alpha)
    return x0, y0, x1, y1, alpha


def make_latent_mask(regions, video):
    """Pool each face over the exact pixel frames represented by its H3 latent token."""
    _, _, time, h, w = video.shape
    width, height = regions["size"]
    mask = torch.zeros((1, 1, time, h, w), dtype=torch.float32, device=video.device)
    index = 0
    for timestep in range(time):
        count = FRAME_PER_TOKEN[timestep % len(FRAME_PER_TOKEN)]
        area = mask[0, 0, timestep]
        for boxes in regions["frames"][index:index + count]:
            for left, top, right, bottom in boxes:
                # One latent-cell margin leaves context near the pixel feather.
                padded = (left * w / width - 1, top * h / height - 1,
                          right * w / width + 1, bottom * h / height + 1)
                patch = ellipse_patch(padded, w, h, video.device)
                if patch is not None:
                    x0, y0, x1, y1, alpha = patch
                    area[y0:y1, x0:x1] = torch.maximum(area[y0:y1, x0:x1], alpha)
        index += count
    return mask.expand_as(video).contiguous().to(video.dtype)


class InPlaceFaceMask:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("MODEL", "LATENT", MASK_KIND, "BOOLEAN", "STRING")
    RETURN_NAMES = ("model", "av_latent", "face_regions", "repair_needed", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "av_latent": ("LATENT",), "images": ("IMAGE",),
            "enabled": ("BOOLEAN", {"default": True}), "detector": (_detector_list(),),
            "confidence": ("FLOAT", {"default": 0.20, "min": 0.05, "max": 0.95, "step": 0.05}),
            "face_margin": ("FLOAT", {"default": 1.22, "min": 1.0, "max": 1.7, "step": 0.01}),
        }}

    def run(self, model, av_latent, images, enabled, detector, confidence, face_margin):
        count, height, width = images.shape[:3]
        regions = {"size": (width, height), "frames": []}
        if not enabled:
            return model, av_latent, regions, False, "面部修复已关闭。"

        samples = av_latent["samples"]
        if not getattr(samples, "is_nested", False) or len(samples.unbind()) != 2:
            raise ValueError("面部修复需要二采采样器输出的 H3 音视频 latent。")
        video, audio = samples.unbind()
        time = video.shape[-3]
        frame_capacity = sum(FRAME_PER_TOKEN[i % len(FRAME_PER_TOKEN)] for i in range(time))
        if count > frame_capacity:
            raise ValueError("二采画面帧数超过对应 H3 latent 的解码帧数。")

        face_detector = _load_detector(detector)
        for image in images:
            mm.throw_exception_if_processing_interrupted()
            boxes = face_detector.predict(_to_bgr_u8(image), conf=confidence, verbose=False)[0].boxes.xyxy.tolist()
            regions["frames"].append([
                ((left + right - (right - left) * face_margin) / 2,
                 (top + bottom - (bottom - top) * face_margin) / 2,
                 (left + right + (right - left) * face_margin) / 2,
                 (top + bottom + (bottom - top) * face_margin) / 2)
                for left, top, right, bottom in boxes if right > left and bottom > top
            ])
        repaired_frames = sum(bool(boxes) for boxes in regions["frames"])
        if not repaired_frames:
            return model, av_latent, regions, False, "二采画面没有检测到脸，直接保存二采结果。"

        latent = dict(av_latent)
        latent["noise_mask"] = NestedTensor((make_latent_mask(regions, video), torch.zeros_like(audio)))
        patched, _ = _mask_via_sampler_only(model)
        patched, _ = _renoised_inpaint(patched)
        message = f"检测到人脸的帧数 {repaired_frames}/{count}，保持音频 latent 固定。"
        print(f"[Qiu H3 InPlace Face Mask] {message}")
        return patched, latent, regions, True, message


class InPlaceFaceComposite:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"base_images": ("IMAGE",), "refined_images": ("IMAGE",), "face_regions": (MASK_KIND,)}}

    def run(self, base_images, refined_images, face_regions):
        count, h, w = base_images.shape[:3]
        if (len(refined_images) < count or refined_images.shape[1:3] != (h, w)
                or face_regions["size"] != (w, h) or len(face_regions["frames"]) != count):
            raise ValueError("修复帧和二采画面的尺寸或时间范围不一致。")
        output = base_images[..., :3].clone()
        for index, boxes in enumerate(face_regions["frames"]):
            if not boxes:
                continue
            mm.throw_exception_if_processing_interrupted()
            mask = torch.zeros((h, w), dtype=torch.float32, device=output.device)
            for box in boxes:
                patch = ellipse_patch(box, w, h, output.device)
                if patch is not None:
                    x0, y0, x1, y1, alpha = patch
                    area = mask[y0:y1, x0:x1]
                    area.copy_(torch.maximum(area, alpha))
            frame = refined_images[index, ..., :3].to(output)
            output[index] = torch.lerp(output[index], frame, mask.unsqueeze(-1).to(output.dtype))
        return (output,)
