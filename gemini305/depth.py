"""与采集、显示无关的轴向深度测量和统计。单位为毫米。"""

import math
from typing import NamedTuple

import numpy as np


GLASS_TO_ORIGIN_MM = 3.95


class RoiDepth(NamedTuple):
    """单帧 ROI 读数，支持具名访问和三元组解包。"""

    z_mm: float | None
    roi_xywh: tuple[int, int, int, int]
    valid_pixels: int


def roi_depth(depth, point, size=5, scale=1.0):
    """从 H×W 深度图的 (x, y) 附近取中位数，返回 RoiDepth。"""
    h, w = depth.shape
    if not 1 <= size <= min(h, w) or size % 2 != 1:
        raise ValueError("ROI 边长必须为正奇数，且不超过图像尺寸。")
    x, y = point
    # 边缘点处移动窗口使其完整留在图内，数组索引顺序仍是 [y, x]。
    x0 = min(max(x - size // 2, 0), w - size)
    y0 = min(max(y - size // 2, 0), h - size)
    region = depth[y0:y0 + size, x0:x0 + size]
    valid = region[(region > 0) & np.isfinite(region)]
    # 正的线性比例保留顺序，直接对 Y16 取中位数再换算可避免整帧浮点转换。
    z = float(np.median(valid) * scale) if valid.size * 2 >= region.size else None
    return RoiDepth(z, (x0, y0, size, size), int(valid.size))


def reference_z_mm(distance_mm, origin="depth-origin"):
    """把尺量距离换算到所选轴向坐标系。前盖玻璃仅对应原生深度坐标系。"""
    if not math.isfinite(distance_mm) or distance_mm <= 0:
        raise ValueError("参考距离必须为正的有限数。")
    if origin == "glass":
        # 3.95 mm 是 Gemini 305 前盖玻璃到深度原点的轴向偏移。
        return distance_mm + GLASS_TO_ORIGIN_MM
    if origin in ("depth-origin", "rgb-origin"):
        return distance_mm
    raise ValueError(f"未知参考起点 {origin}")


def summarize_readings(readings_mm, *, reference_mm=None):
    """汇总按时间排列的逐帧 Z。reference_mm 可选，且需已换算到同一坐标系。"""
    readings = np.asarray(list(readings_mm), dtype=np.float64)
    valid = np.isfinite(readings) & (readings > 0)
    values = readings[valid]
    # 有效读数至少达到一半，才给出整组中位数与基于该中位数的偏差。
    z = float(np.median(values)) if values.size * 2 >= readings.size and values.size else None
    report = {
        "frames": int(readings.size),
        "valid_frames": int(valid.sum()),
        "median_depth_mm": z,
        "p05_mm": float(np.percentile(values, 5)) if values.size else None,
        "p95_mm": float(np.percentile(values, 95)) if values.size else None,
        "temporal_std_mm": float(np.std(values)) if values.size > 1 else None,
        "peak_to_peak_mm": float(np.ptp(values)) if values.size else None,
    }
    # 按原帧序判断相邻关系，跳过掉帧两侧的间隔。
    adjacent = valid[:-1] & valid[1:]
    report["max_adjacent_jump_mm"] = (
        float(np.max(np.abs(readings[1:][adjacent] - readings[:-1][adjacent]))) if adjacent.any() else None
    )
    if reference_mm is not None:
        reference_mm = reference_z_mm(reference_mm)
        error = z - reference_mm if z is not None else None
        report.update(
            reference_z_mm=reference_mm,
            signed_error_mm=error,
            signed_error_pct=100 * error / reference_mm if error is not None else None,
            p95_absolute_error_mm=float(np.percentile(np.abs(values - reference_mm), 95)) if values.size else None,
        )
    return report


def summarize_planar_roi(depth_mm, truth_mm):
    """评估 N×H×W 平面 ROI。truth_mm 为该 ROI 的单一轴向参考值。"""
    valid = (depth_mm > 0) & np.isfinite(depth_mm)
    fill = 100 * valid.mean(axis=(1, 2))
    result = {
        "fill_pct_mean": float(fill.mean()),
        "fill_pct_min_frame": float(fill.min()),
        "frames_without_valid_pixels": int((fill == 0).sum()),
    }
    if not valid.any():
        return result
    # 每帧先取空间中位数，再取时间中位数。绝对误差 P95 使用所有有效像素。
    samples = np.where(valid, depth_mm, np.nan)
    frame_medians = np.nanmedian(samples[fill > 0], axis=(1, 2))
    median = float(np.median(frame_medians))
    result.update(
        median_depth_mm=median,
        signed_bias_mm=median - truth_mm,
        p95_absolute_error_mm=float(np.percentile(np.abs(depth_mm[valid] - truth_mm), 95)),
    )
    # 经常可见的像素才用于比较跨帧标准差，至少要有两个有效样本。
    recurring = valid.sum(axis=0) >= max(2, int(np.ceil(0.8 * depth_mm.shape[0])))
    if recurring.any():
        result["median_pixel_temporal_std_mm"] = float(
            np.median(np.nanstd(samples[:, recurring], axis=0, dtype=np.float64))
        )
    return result
