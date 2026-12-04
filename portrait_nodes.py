"""Optional portrait crops and track-bound H3 reference conditioning."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
import torch.nn.functional as F

from nodes import LoadImage
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo, _empty_av_latent

from .nodes import _affine_crop, _detector_list, _load_detector, _to_bgr_u8
from .nodes_accelerated import H3ProgressiveFaceJobs, _scalar


CATEGORY = "Qiu/H3 FaceRefine"
SLOTS = tuple(f"ref_{number}" for number in range(1, 7))
UNUSED = "(none)"
MAPPING_TYPE = "QIU_H3_PROMPT_FACE_MAPPING"


def missing(image):
    return image is None or image.shape[1:3] == (1, 1)


def references():
    return {name: ("IMAGE",) for name in SLOTS}


class OptionalPortrait(LoadImage):
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("portrait",)

    @classmethod
    def INPUT_TYPES(cls):
        options, properties = LoadImage.INPUT_TYPES()["required"]["image"]
        return {"required": {"image": ([UNUSED, *options], {**properties, "default": UNUSED})}}

    @classmethod
    def VALIDATE_INPUTS(cls, image):
        return True if image == UNUSED else LoadImage.VALIDATE_INPUTS(image)

    @classmethod
    def IS_CHANGED(cls, image):
        return UNUSED if image == UNUSED else LoadImage.IS_CHANGED(image)

    def load_image(self, image):
        if image == UNUSED:
            return (torch.zeros((1, 1, 1, 3)),)
        return (super().load_image(image)[0][:1],)


class PortraitCrop:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("portrait", "crop_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mode": (["auto", "manual"], {"default": "auto"}),
            "detector": (_detector_list(),),
            "head_margin": ("FLOAT", {"default": 2.1, "min": 1.2, "max": 3.5, "step": 0.1}),
        }, "optional": {"manual_image": ("IMAGE",)}}

    def run(self, image, mode, detector, head_margin, manual_image=None):
        if missing(image):
            return (image, "unused")
        if mode == "manual":
            if missing(manual_image):
                raise ValueError("Connect Olm Drag Crop before using manual mode.")
            return (manual_image[:1, ..., :3], "manual")

        frame = image[:1, ..., :3]
        model = _load_detector(detector)
        boxes = model.predict(_to_bgr_u8(frame[0]), conf=0.2, verbose=False)[0].boxes.xyxy.tolist()
        if not boxes:
            return (frame, "no face detected; use manual crop")

        x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        height, width = frame.shape[1:3]
        side = min(float(width), float(height), max(x1 - x0, y1 - y0) * head_margin)
        left = min(max(0.0, (x0 + x1 - side) / 2), width - side)
        top = min(max(0.0, (y0 + y1 - side) / 2 - 0.12 * (y1 - y0)), height - side)
        size = max(32, min(512, round(side)))
        crop = _affine_crop(frame, (left, top, side, side), size, size)
        return (crop, "auto: largest face with head margin")


class FaceJobsSix(H3ProgressiveFaceJobs):
    CATEGORY = CATEGORY

    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        spec["required"]["max_faces_to_refine"] = ("INT", {"default": 6, "min": 1, "max": 6, "step": 1})
        spec["required"]["faces_per_atlas"] = ("INT", {"default": 6, "min": 1, "max": 6, "step": 1})
        return spec

    def run(self, **inputs):
        if abs(float(inputs["fps"]) - 24.0) > 0.01:
            raise ValueError("This MiniMax H3 face repair workflow expects a 24 fps source video.")
        return super().run(**inputs)


def ordered_slots(plan_report):
    return json.loads(_scalar(plan_report))["selected_track_ids"]


def portraits_by_track(plan_report, supplied, mapping=None):
    if mapping is None:
        bindings = zip(SLOTS, ordered_slots(plan_report))
    else:
        bindings = ((SLOTS[picture - 1], track) for track, picture in _scalar(mapping).items())
    return {track: image for slot, track in bindings
            if not missing(image := _scalar(supplied.get(slot)))}


class SourceMotionAtlas:
    CATEGORY = CATEGORY
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True, False)
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("motion_atlases", "comparison")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_images": ("IMAGE",), "base_atlases": ("IMAGE",),
            "transforms": ("H3FACEXFORM",),
            "mode": (["grayscale", "rgb"], {"default": "grayscale"}),
            "reference_size": ("INT", {"default": 384, "min": 192, "max": 768, "step": 32}),
        }}

    def run(self, source_images, base_atlases, transforms, mode, reference_size):
        source = _scalar(source_images)
        mode, size = _scalar(mode), int(_scalar(reference_size))
        if not transforms:
            return [], source.new_full((1, size, size * 2, 3), 0.12)
        source_count, source_h, source_w = source.shape[:3]
        base_count = int(transforms[0]["source_frames"])
        base_w, base_h = transforms[0]["src_size"]
        source_projected = "motion_source_indices" in transforms[0]
        if not source_projected and abs((source_w / source_h) / (base_w / base_h) - 1) > 0.08:
            raise ValueError("原片和二采成片画幅差异太大。请先将原片裁成相同画幅并对齐位置。")
        # Stage 2 can repeat the last original frame to reach the H3 length grid.
        allowed_tail = max(16, 90 - source_count)
        if not source_projected and base_count > source_count + allowed_tail:
            raise ValueError(f"原片只有 {source_count} 帧，二采有 {base_count} 帧，超出尾帧补齐范围。请使用同一片段、同一起始帧。")

        motion, pairs = [], []
        for atlas, transform in zip(base_atlases, transforms, strict=True):
            canvas_w, _ = transform["canvas"]
            scale = size / canvas_w
            indices = (transform["motion_source_indices"] if source_projected else
                       [min(idx, source_count - 1) for idx in transform["source"]])
            out = source.new_full((len(indices), size, size, 3), 0.12)
            # Normalized boxes keep different source resolutions aligned. Each
            # chunk of source frames is reused across all tracks in that window.
            for start in range(0, len(indices), 8):
                stop = min(start + 8, len(indices))
                frames = source[indices[start:stop], ..., :3].movedim(-1, 1).float()
                for record in transform["multi_face_tracks"]:
                    ox, oy = (round(origin * scale) for origin in record["origin"])
                    right, bottom = (round((origin + transform["atlas_cell"]) * scale)
                                     for origin in record["origin"])
                    if source_projected:
                        coordinates = record["motion_source_boxes"][start:stop]
                        box_w, box_h = source_w, source_h
                    else:
                        coordinates = record["boxes"][start:stop]
                        box_w, box_h = base_w, base_h
                    boxes = source.new_tensor([box or (0, 0, 1, 1) for box in coordinates], dtype=torch.float32)
                    x, y, w, h = boxes.unbind(dim=-1)
                    theta = boxes.new_zeros((len(boxes), 2, 3))
                    theta[:, 0, 0], theta[:, 1, 1] = w / box_w, h / box_h
                    theta[:, 0, 2] = (2 * x + w) / box_w - 1
                    theta[:, 1, 2] = (2 * y + h) / box_h - 1
                    target_shape = (stop - start, 3, bottom - oy, right - ox)
                    grid = F.affine_grid(theta, target_shape, align_corners=False)
                    tile = F.grid_sample(frames, grid, align_corners=False, padding_mode="border").movedim(1, -1)
                    if mode == "grayscale":
                        tile = (tile * tile.new_tensor((0.299, 0.587, 0.114))).sum(dim=-1, keepdim=True).expand_as(tile)
                    if source_projected:
                        visible = torch.tensor([box is not None for box in coordinates], device=tile.device)
                        tile = torch.where(visible.view(-1, 1, 1, 1), tile, 0.12)
                    out[start:stop, oy:bottom, ox:right] = tile
            motion.append(out)
            if len(pairs) < 4:
                middle = min(transform["valid_frames"] - 1,
                             transform.get("handoff_context_frames", 0) + transform.get("new_frames", 1) // 2)
                base = F.interpolate(atlas[middle:middle + 1].movedim(-1, 1).float(),
                                     size=(size, size), mode="bilinear", align_corners=False).movedim(1, -1)
                pairs.append(torch.cat((base.cpu(), out[middle:middle + 1].cpu()), dim=2))
        return (motion, torch.cat(pairs, dim=0))


class AtlasConditioning:
    CATEGORY = CATEGORY
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True, True)
    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("conditioning", "av_latents")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",), "vae": ("VAE",),
            "transforms": ("H3FACEXFORM",), "plan_report": ("STRING", {"forceInput": True}),
            "prompt": ("STRING", {"multiline": True}),
        }, "optional": {**references(), "motion_atlases": ("IMAGE",), "portrait_mapping": (MAPPING_TYPE,)}}

    def run(self, clip, vae, transforms, plan_report, prompt, motion_atlases=None, portrait_mapping=None, **portraits):
        clip, vae, prompt = _scalar(clip), _scalar(vae), _scalar(prompt)
        refs = portraits_by_track(plan_report, portraits, portrait_mapping)
        if motion_atlases is not None and len(motion_atlases) != len(transforms):
            raise ValueError("原片动作窗口数量与二采窗口数量不一致。")
        cache = {}
        conditions, latents = [], []
        for window, transform in enumerate(transforms):
            width, height = transform["canvas"]
            frames = transform["frames"]
            rows, cols = map(int, transform["atlas_layout"].split("x"))
            binding = tuple((index, record["track_id"]) for index, record in enumerate(transform["multi_face_tracks"])
                            if record["track_id"] in refs)
            key = (width, height, rows, cols, binding, window if motion_atlases is not None else None)
            if key not in cache:
                image_refs = {}
                guidance = [prompt, f"The video uses a fixed {rows}-row by {cols}-column face grid."]
                for n, (cell, track) in enumerate(binding):
                    row, col = divmod(cell, cols)
                    image_refs[f"ref_image_{n}"] = refs[track]
                    guidance.append(f"Use <Picture {n + 1}> as the face identity only in row {row + 1}, column {col + 1}, counted from top left.")
                video_refs = None
                if motion_atlases is not None:
                    video_refs = {"ref_video_0": motion_atlases[window]}
                    guidance.append("Follow <Video 1> for the timing and motion of the corresponding faces in each cell: blinks, gaze, expression changes, lip shapes and head turns. Keep the identity and appearance established by the target clip and the Picture references.")
                condition, latent = MiniMaxH3ReferenceToVideo.execute(
                    clip=clip, vae=vae, prompt="\n".join(guidance), width=width, height=height,
                    length=frames, ref_image_size="match", ref_images=image_refs, ref_videos=video_refs,
                ).result
                cache[key] = condition
            else:
                latent, _ = _empty_av_latent(width, height, frames)
            conditions.append(cache[key])
            latents.append(latent)
        return conditions, latents


class AtlasOverview:
    CATEGORY = CATEGORY
    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("comparison",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"atlases": ("IMAGE",), "transforms": ("H3FACEXFORM",),
                             "plan_report": ("STRING", {"forceInput": True})},
                "optional": {**references(), "portrait_mapping": (MAPPING_TYPE,)}}

    def run(self, atlases, transforms, plan_report, portrait_mapping=None, **portraits):
        slots = ordered_slots(plan_report)
        refs = portraits_by_track(plan_report, portraits, portrait_mapping)
        assignments = _scalar(portrait_mapping) if portrait_mapping is not None else None
        samples = {}
        for atlas, transform in zip(atlases, transforms):
            size = transform["atlas_cell"]
            for record in transform["multi_face_tracks"]:
                track = record["track_id"]
                if track in samples or not any(record["detected"]):
                    continue
                frame = record["detected"].index(True)
                x, y = record["origin"]
                samples[track] = atlas[frame:frame+1, y:y+size, x:x+size]

        panel_width, panel_height = 220, 242
        sheet = Image.new("RGB", (panel_width * max(1, len(slots)), panel_height * 2), "#181a1d")
        draw = ImageDraw.Draw(sheet)
        for index, track in enumerate(slots):
            x = index * panel_width
            for row, (name, sample) in enumerate((("VIDEO", samples.get(track)), ("REF", refs.get(track)))):
                y = row * panel_height
                if row == 1 and assignments is not None:
                    header = (f"Picture {assignments[track]}  (track {track})" if track in assignments
                              else f"Skipped  (track {track})")
                else:
                    header = f"{name} {index + 1}  (track {track})"
                draw.text((x + 10, y + 9), header, fill="white")
                if sample is not None:
                    pixels = (sample[0, ..., :3].detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
                    thumb = ImageOps.contain(Image.fromarray(pixels), (200, 200))
                    sheet.paste(thumb, (x + (panel_width - thumb.width)//2, y + 30))
                elif row == 1:
                    draw.text((x + 10, y + 37), "No reference loaded", fill="#aab0b7")
        image = torch.from_numpy(np.asarray(sheet, dtype=np.float32) / 255).unsqueeze(0)
        return (image,)
