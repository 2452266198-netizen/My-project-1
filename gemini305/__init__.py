"""Gemini 305 采集、校正和测距的测试接口。

公开接口集中在 __all__。载入本包只注册类型和函数，取流与加载模型由调用者显式启动。
"""

from .calibration import checkerboard_points, estimate_checkerboard_pose, rectify
from .capture import (
    DepthFrame,
    DepthProfile,
    RgbdStream,
    StereoPair,
    capture_depth_batch,
    capture_rgbd_scene,
    depth_to_mm,
    open_depth,
    open_latest_stereo,
    open_rgbd,
    open_stereo,
)
from .depth import RoiDepth, reference_z_mm, roi_depth, summarize_planar_roi, summarize_readings
from .paths import camera_labels
from .stereo import FastFoundationStereo, FastStereoResult, metric_depth

__all__ = [
    "DepthFrame", "DepthProfile", "FastFoundationStereo", "FastStereoResult", "RgbdStream", "RoiDepth", "StereoPair",
    "camera_labels", "capture_depth_batch", "capture_rgbd_scene", "checkerboard_points", "depth_to_mm",
    "estimate_checkerboard_pose", "metric_depth", "open_depth", "open_latest_stereo", "open_rgbd", "open_stereo", "rectify",
    "reference_z_mm", "roi_depth", "summarize_planar_roi", "summarize_readings",
]
