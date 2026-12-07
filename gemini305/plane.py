"""在校正左目坐标系中拟合平面并计算测点偏差。长度单位均为毫米。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthPlane:
    """平面满足 normal · X = offset_mm，法向量为单位向量，offset_mm 为正。"""

    normal: np.ndarray
    offset_mm: float
    rms_mm: float
    inlier_fraction: float

    @property
    def tilt_deg(self):
        """平面法向与光轴的锐角，正对相机时接近 0°。"""
        return float(np.degrees(np.arccos(np.clip(abs(self.normal[2]), 0, 1))))


def _rays(x, y, projection):
    # 校正投影矩阵的左侧 3×3 是内参。把每条射线写成 Z 分量为 1 的向量。
    fx, fy = projection[0, 0], projection[1, 1]
    cx, cy = projection[0, 2], projection[1, 2]
    return np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)), axis=-1)


def fit_depth_plane(depth_mm, projection, roi, *, threshold_mm=3.0):
    """从矩形 (x, y, w, h) 的有效轴向 Z 拟合主平面。点不足或无主平面时抛出 ValueError。"""
    x, y, w, h = roi
    image_h, image_w = depth_mm.shape
    if min(w, h) < 8 or x < 0 or y < 0 or x + w > image_w or y + h > image_h:
        raise ValueError("Select a rectangle at least 8x8 px inside the image.")
    if not np.isfinite(threshold_mm) or threshold_mm <= 0:
        raise ValueError("Plane inlier threshold must be positive and finite.")
    z = depth_mm[y:y + h, x:x + w]
    rows, cols = np.nonzero((z > 0) & np.isfinite(z))
    if len(rows) < max(30, z.size / 4):
        raise ValueError("Too few valid depth pixels. Select a clearer surface.")

    # 框选时才计算。均匀下采样控制大框开销，保留整块 ROI 的空间分布。
    if len(rows) > 4096:
        indices = np.linspace(0, len(rows) - 1, 4096, dtype=int)
        rows, cols = rows[indices], cols[indices]
    points = _rays(cols + x, rows + y, projection) * z[rows, cols, None]

    # RANSAC 用三个三维点生成候选，按垂距选内点最多的一组，排除边缘或遮挡点。
    rng = np.random.default_rng(0)
    a, b, c = np.moveaxis(points[rng.integers(len(points), size=(64, 3))], 1, 0)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 1e-6
    if not usable.any():
        raise ValueError("Depth points do not span a plane.")
    normals = normals[usable] / lengths[usable, None]
    offsets = np.einsum("ij,ij->i", normals, a[usable])
    candidates = np.abs(points @ normals.T - offsets) <= threshold_mm
    inliers = candidates[:, candidates.sum(axis=0).argmax()]
    min_support = max(30, 0.65 * len(points))
    if inliers.sum() < min_support:
        raise ValueError("No dominant plane. Avoid edges or mixed surfaces.")

    # 对 RANSAC 内点再做一次最小二乘拟合，最小奇异值对应平面法向。
    accepted = points[inliers]
    center = accepted.mean(axis=0)
    _, spread, directions = np.linalg.svd(accepted - center, full_matrices=False)
    if spread[1] <= 1e-6:
        raise ValueError("Depth points do not span a plane.")
    normal = directions[-1]
    offset = float(normal @ center)
    if offset <= 0:
        normal, offset = -normal, -offset
    if offset <= 1e-6:
        raise ValueError("Reference plane is too close to the camera origin.")

    residuals = points @ normal - offset
    inliers = np.abs(residuals) <= threshold_mm
    if inliers.sum() < min_support:
        raise ValueError("Unstable plane fit. Select a smaller flat surface.")
    rms = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
    return DepthPlane(normal, offset, rms, float(inliers.mean()))


def plane_depth_at(plane, projection, point, measured_z_mm=None):
    """返回 (平面预期 Z, 实测点有符号垂距)，单位 mm。无有效交点或实测值时对应项为 None。"""
    ray = _rays(*point, projection)
    incidence = float(plane.normal @ ray)
    if incidence <= 1e-6:
        return None, None
    expected_z = plane.offset_mm / incidence
    if measured_z_mm is None or not np.isfinite(measured_z_mm) or measured_z_mm <= 0:
        return expected_z, None
    return expected_z, float(measured_z_mm * incidence - plane.offset_mm)
