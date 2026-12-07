"""Fast-FoundationStereo 推理及视差到毫米的换算。"""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .calibration import rectify
from .paths import DEFAULT_MODEL


DEPTH_RANGE_MM = (40, 2000)
LEFT_RIGHT_TOLERANCE_PX = 2.0


def prepare(image):
    """把 H×W×3 BGR 图转换成连续的 1×3×Hpad×Wpad float32 张量。"""
    # NVIDIA ONNX 输入为 ImageNet 归一化后的 RGB。只向右、下补齐模型的步长。
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb -= np.array([123.675, 116.28, 103.53], dtype=np.float32)
    rgb /= np.array([58.395, 57.12, 57.375], dtype=np.float32)
    h, w = rgb.shape[:2]
    rgb = np.pad(rgb, ((0, -h % 32), (0, -w % 32), (0, 0)), mode="edge")
    # HWC 转为 CHW 后再加 batch 轴，保持 ONNX 输入连续存放。
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def create_session(model=DEFAULT_MODEL):
    """加载 ONNX 并返回 CUDA 优先的 ORT Session。启动前按 AGENTS.md 核对资源。"""
    import onnxruntime as ort
    import torch

    ort.set_default_logger_severity(3)
    # 导入带 CUDA 的 PyTorch 会加载环境已有的 cuBLAS/cuDNN 运行库，供 ORT 复用。
    if not torch.cuda.is_available():
        raise RuntimeError("当前 Python 环境没有可用的 CUDA GPU。")
    ort.preload_dlls()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), options,
                                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime 未能启用 CUDA 推理。")
    return session


def infer(session, first, second, repeats):
    """推理已校正的左右 BGR 图，返回 H×W 像素视差与各次 ORT 调用耗时 ms。"""
    h, w = first.shape[:2]
    tensors = {"left_image": prepare(first), "right_image": prepare(second)}
    times = []
    for _ in range(repeats):
        start = perf_counter()
        disparity, = session.run(None, tensors)
        times.append((perf_counter() - start) * 1000)
    # 补边只用于推理，输出裁回原图尺寸，保持视差和像素坐标对应。
    return disparity[0, 0, :h, :w], times


def metric_depth(disparity, focal_baseline, reverse=None):
    """由浮点像素视差求校正左目的毫米 Z。可提供已翻回右图坐标的反向视差。"""
    yy, xx = np.indices(disparity.shape, np.float32)
    matched_x = np.where(np.isfinite(disparity), xx - disparity, -1)
    inside = (disparity > 0) & (matched_x >= 0) & (matched_x < disparity.shape[1] - 1)
    model_depth = np.full_like(disparity, np.nan)
    # Z = fx_rect * baseline_mm / disparity_px。
    np.divide(focal_baseline, disparity, where=inside, out=model_depth)
    near, far = DEPTH_RANGE_MM
    valid = (model_depth >= near) & (model_depth <= far)
    if reverse is not None:
        # 在预测的右图对应点插值取反向视差，再用像素阈值判断左右一致性。
        right_disparity = cv2.remap(reverse, matched_x, yy, cv2.INTER_LINEAR, borderValue=0)
        valid &= (right_disparity > 0) & (np.abs(disparity - right_disparity) <= LEFT_RIGHT_TOLERANCE_PX)
    model_depth[~valid] = np.nan
    return model_depth


@dataclass(frozen=True)
class FastStereoResult:
    """模型输出和量纲。inference_ms 为 ORT 调用时间，单位毫秒。"""

    left_rectified_bgr: np.ndarray
    depth_mm: np.ndarray
    disparity_px: np.ndarray
    inference_ms: float
    checked_right: bool


class FastFoundationStereo:
    """初始化一次校正映射和模型，连续处理实拍或回放的左右图。"""

    def __init__(self, calibration, *, width=480, model=DEFAULT_MODEL, session=None):
        """预计算本组标定的映射。已有 session 可复用，也可以注入测试替身。"""
        meta = calibration["left"]
        self.source_size = (meta["width"], meta["height"])
        self.size = (width, round(width * self.source_size[1] / self.source_size[0]))
        if min(self.size) < 128:
            raise ValueError("左右图的推理宽、高至少需要 128 像素。")
        self._maps, self.projection, self.left_rotation, self.focal_baseline, self.baseline_mm = rectify(
            calibration, self.size
        )
        self.session = create_session(model) if session is None else session

    def predict_images(self, left_bgr, right_bgr, *, check_right=False):
        """接收原始 BGR 双目图，返回极线校正左目坐标下的轴向 Z。"""
        expected = (*self.source_size[::-1], 3)
        if left_bgr.shape != expected or right_bgr.shape != expected:
            raise ValueError(f"左右图应与采集标定一致，形状为 {expected}。")
        left, right = [cv2.remap(image, *maps, cv2.INTER_LINEAR)
                       for image, maps in zip((left_bgr, right_bgr), self._maps)]
        disparity, elapsed = infer(self.session, left, right, repeats=1)
        reverse = None
        if check_right:
            # 交换左右并水平翻转，令反向输入也满足模型要求的正视差方向。
            reverse, reverse_time = infer(self.session, right[:, ::-1], left[:, ::-1], repeats=1)
            reverse = np.ascontiguousarray(reverse[:, ::-1])
            elapsed.extend(reverse_time)
        depth = metric_depth(disparity, self.focal_baseline, reverse)
        return FastStereoResult(left, depth, disparity, sum(elapsed), check_right)

    def predict_pair(self, pair, *, check_right=False):
        """推理由 open_stereo().read() 取得的一对同步帧。"""
        return self.predict_images(pair.left_bgr, pair.right_bgr, check_right=check_right)
