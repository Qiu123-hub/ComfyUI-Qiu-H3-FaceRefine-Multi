"""Add the six-face atlas workflow without replacing Carasibana's node IDs."""

from .nodes_accelerated import (
    H3AcceleratedFaceMerge,
    H3AcceleratedMultiFaceDenoise,
    H3ProgressiveLatentSampler,
)
from .face_tracking import FaceSelectFrameRate, TargetFaceTracker, TrackedFaceJobs
from .sam_face_tracking import SAM31FaceRecovery
from .portrait_nodes import (
    AtlasConditioning,
    AtlasOverview,
    FaceJobsSix,
    OptionalPortrait,
    PortraitCrop,
    SourceMotionAtlas,
)
from .inplace_faces import InPlaceFaceComposite, InPlaceFaceMask
from .prompt_mapping import PromptFaceMapping, PromptMappedDenoise, PromptMappedMerge
from .source_face_projection import AutoVisionSourceRoleMapper, ProjectedFaceJobs, RedetectedFaceJobs, SourceRoleMapper
from .target_role_selection import PromptMatchedFaceJobs, PromptRoleFaceJobs, PromptRoleSelection


NODE_CLASS_MAPPINGS = {
    "QiuH3FaceJobsSix": FaceJobsSix,
    "QiuH3AtlasConditioning": AtlasConditioning,
    "QiuH3AtlasOverview": AtlasOverview,
    "QiuH3OptionalPortrait": OptionalPortrait,
    "QiuH3PortraitCrop": PortraitCrop,
    "QiuH3AtlasDenoise": H3AcceleratedMultiFaceDenoise,
    "QiuH3AtlasSampler": H3ProgressiveLatentSampler,
    "QiuH3AtlasMerge": H3AcceleratedFaceMerge,
    "QiuH3SourceMotionAtlas": SourceMotionAtlas,
    "QiuH3InPlaceFaceMask": InPlaceFaceMask,
    "QiuH3InPlaceFaceComposite": InPlaceFaceComposite,
    "QiuH3PromptFaceMapping": PromptFaceMapping,
    "QiuH3PromptMappedDenoise": PromptMappedDenoise,
    "QiuH3PromptMappedMerge": PromptMappedMerge,
    "QiuH3SourceRoleMapper": SourceRoleMapper,
    "QiuH3ProjectedFaceJobs": ProjectedFaceJobs,
    "QiuH3RedetectedFaceJobs": RedetectedFaceJobs,
    "QiuH3SourceRoleAutoVision": AutoVisionSourceRoleMapper,
    "QiuH3TargetFaceTracker": TargetFaceTracker,
    "QiuH3TrackedFaceJobs": TrackedFaceJobs,
    "QiuH3SAM31FaceRecovery": SAM31FaceRecovery,
    "QiuH3FaceSelectFrameRate": FaceSelectFrameRate,
    "QiuH3PromptRoleSelection": PromptRoleSelection,
    "QiuH3PromptRoleFaceJobs": PromptRoleFaceJobs,
    "QiuH3PromptMatchedFaceJobs": PromptMatchedFaceJobs,
}

NODE_DISPLAY_NAME_MAPPINGS = dict(zip(NODE_CLASS_MAPPINGS, (
    "H3 · 1–6 人同窗修脸",
    "H3 · 按编号绑定脸部参考图",
    "H3 · 选中人脸与参考图预览",
    "H3 · 加载可选参考图",
    "H3 · 自动或框选大头照",
    "H3 · 多脸区域降噪",
    "H3 · 多脸分窗采样",
    "H3 · 多脸贴回原视频",
    "H3 · 原片人脸动作参考",
    "H3 · 二采原位置修脸蒙版",
    "H3 · 面部像素贴回二采画面",
    "H3 · 读一采二采提示词配对角色",
    "H3 · 仅为已映射的脸降噪",
    "H3 · 仅贴回已经确认的角色",
    "H3 · 按提示词选原片角色并合并轨迹",
    "H3 · 原片轨迹对齐二采并裁脸",
    "H3 · 二采逐帧检脸并裁脸",
    "H3 · 按原提示词在原片选角 · 自动视觉补判",
    "H3 · 二采多人脸双向追踪",
    "H3 · 按已确认人脸轨迹打包三采",
    "H3 · SAM 3.1 人脸追踪补检",
    "H3 · 视频和检测框同步转帧率",
    "H3 · 按提示词在二采找角色",
    "H3 · 只打包已确认角色",
    "H3 · 旧版匹配后按角色去重",
)))
