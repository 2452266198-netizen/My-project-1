"""实时预览 Gemini 305 双目 RGB 和 Fast-FoundationStereo 深度。"""

import argparse
from collections import deque
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .capture import open_latest_stereo
from .depth import roi_depth
from .paths import DEFAULT_MODEL
from .plane import fit_depth_plane, plane_depth_at
from .stereo import DEPTH_RANGE_MM, FastFoundationStereo, create_session


WINDOW = "Gemini 305 | Fast-FoundationStereo Live"
HEADER_HEIGHT = 106
PLANE_HEADER_HEIGHT = 172


class PlaneProbe:
    """管理同一帧坐标中的框选参考面和点击测点。"""

    def __init__(self, projection, size):
        self.projection = projection
        self.width, self.height = size
        self.point = (self.width // 2, self.height // 2)
        self.enabled = False
        self.depth = None
        self.reset()

    def reset(self):
        self.plane = None
        self.fit_roi = None
        self.error = ""
        self.drag_start = None
        self.drag_roi = None

    @property
    def header_height(self):
        return PLANE_HEADER_HEIGHT if self.enabled else HEADER_HEIGHT

    def pick(self, event, x, y, _flags, _params):
        """普通模式点击测量。平面模式点击查询，拖动后在最后显示的深度帧中拟合。"""
        y -= self.header_height
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < 2 * self.width and 0 <= y < self.height:
            self.point = (x % self.width, y)
            if self.enabled:
                self.drag_start = self.point
                self.drag_panel = x // self.width
            return
        if self.drag_start is None or event not in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            return

        # 把拖动位置限制在开始的那一栏，两栏共享相同的图像坐标。
        col = min(max(x - self.drag_panel * self.width, 0), self.width - 1)
        row = min(max(y, 0), self.height - 1)
        x1, y1 = self.drag_start
        roi = (min(x1, col), min(y1, row), abs(x1 - col) + 1, abs(y1 - row) + 1)
        if event == cv2.EVENT_MOUSEMOVE:
            self.drag_roi = roi
            return

        self.drag_start = self.drag_roi = None
        if max(roi[2:]) <= 4 or self.depth is None:
            return  # 小幅鼠标抖动按点击处理，保留已有参考面。
        try:
            plane = fit_depth_plane(self.depth, self.projection, roi)
        except ValueError as error:
            self.error = str(error)
            return
        self.plane, self.fit_roi, self.error = plane, roi, ""
        self.point = (roi[0] + roi[2] // 2, roi[1] + roi[3] // 2)

    def lines(self, measured_z):
        """组织参考平面、该像素预期 Z 和有符号垂距的显示文字。"""
        if self.plane is None:
            return ["Plane mode | Drag a rectangle on a flat surface",
                    self.error or "Select the flat part away from object edges.", "R clear | P exit plane mode"]

        plane_z, normal_error = plane_depth_at(self.plane, self.projection, self.point, measured_z)
        z_text = f"{plane_z:.1f} mm" if plane_z is not None else "--"
        error_text = f"{normal_error:+.1f} mm" if normal_error is not None else "--"
        x, y, w, h = self.fit_roi
        px, py = self.point
        location = "" if x <= px < x + w and y <= py < y + h else " (outside fit ROI)"
        return [
            f"Plane Z {z_text}  |  Normal error {error_text}{location}",
            (f"Camera to plane {self.plane.offset_mm:.1f} mm  |  Tilt {self.plane.tilt_deg:.1f} deg  |  "
             f"Fit RMS {self.plane.rms_mm:.1f} mm  |  {self.plane.inlier_fraction:.0%} inliers"),
            self.error or "Click to probe | Drag to refit | R clear | P exit plane mode",
        ]


def render(left, depth, probe, serial, delta, fps, inferred_ms, check_right):
    near, far = DEPTH_RANGE_MM
    valid = np.isfinite(depth)
    log_color = np.log(np.where(valid, depth, near) / near) * 255 / np.log(far / near)
    depth_view = cv2.applyColorMap(np.clip(log_color, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    depth_view[~valid] = 0
    h, w = depth.shape
    point = probe.point
    x, y = point
    distance, _, valid_pixels = roi_depth(depth, point)

    color = (80, 235, 110) if distance is not None else (35, 165, 255)
    rectangle = (probe.drag_roi or probe.fit_roi) if probe.enabled else None
    for tile in (left, depth_view):
        if rectangle is not None:
            x0, y0, rw, rh = rectangle
            cv2.rectangle(tile, (x0, y0), (x0 + rw - 1, y0 + rh - 1), (0, 220, 255), 1)
        cv2.drawMarker(tile, point, (15, 15, 15), cv2.MARKER_CROSS, 17, 3)
        cv2.drawMarker(tile, point, color, cv2.MARKER_CROSS, 17, 1)

    image = cv2.hconcat((left, depth_view))
    canvas = cv2.copyMakeBorder(image, probe.header_height, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    depth_text = f"{distance:.1f} mm" if distance is not None else "--"
    mode = "left-right check" if check_right else "single pass"
    rate_text = f"{fps:.1f} FPS" if fps is not None else "warming up"
    rows = [
        f"{serial}  |  {w}x{h}  |  {mode}  |  stereo delta {delta} us",
        f"Model Z {depth_text}  ({valid_pixels}/25 px) at ({x}, {y})  |  {rate_text}  |  {inferred_ms:.0f} ms inference",
        "Click to measure  |  P plane mode  |  C left-right check  |  Q / Esc exit",
        "Rectified left RGB",
    ]
    if probe.enabled:
        rows.extend(probe.lines(distance))
    for row, text in enumerate(rows, 1):
        cv2.putText(canvas, text, (12, 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Fast-FoundationStereo depth", (w + 12, 88), cv2.FONT_HERSHEY_SIMPLEX,
                0.53, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, canvas)
    return distance, valid_pixels, float(valid.mean())


def preview(reader, session, *, width, check_right):
    """等待首个帧头后复用一个模型，显示最新一对左右帧生成的结果。"""
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    startup = np.full((96, 960, 3), 20, dtype=np.uint8)
    cv2.putText(startup, "Waiting for Gemini 305 stereo frames...", (16, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, startup)
    while (header := reader.read_header()) is None:
        if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return

    serial, calibration = header
    meta = calibration["left"]
    source_w, source_h = meta["width"], meta["height"]
    model = FastFoundationStereo(calibration, width=width, session=session)
    w, h = model.size
    probe = PlaneProbe(model.projection, model.size)
    completed = deque(maxlen=31)
    frames = 0
    print(f"Stereo {serial} | input {source_w}x{source_h} | inference {w}x{h} | baseline {model.baseline_mm:.3f} mm",
          flush=True)

    cv2.setMouseCallback(WINDOW, probe.pick)
    while True:
        packet = reader.read()
        if packet is not None:
            delta = packet.timestamp_delta_us
            result = model.predict_pair(packet, check_right=check_right)
            probe.depth = result.depth_mm
            completed.append(perf_counter())
            fps = (len(completed) - 1) / (completed[-1] - completed[0]) if len(completed) > 1 else None
            z, valid_pixels, fill = render(result.left_rectified_bgr, result.depth_mm, probe, serial, delta, fps,
                                           result.inference_ms, check_right)
            frames += 1
            if frames == 1 or frames % 90 == 0:
                print(json.dumps(dict(frames=frames, fps=round(fps, 2) if fps else None,
                                      check_right=check_right, stereo_delta_us=delta,
                                      z_mm=round(z, 2) if z is not None else None,
                                      valid_pixels=valid_pixels, fill_pct=round(100 * fill, 2))),
                      flush=True)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if key in (ord("c"), ord("C")):
            check_right = not check_right
            completed.clear()
            # 检查模式改变深度有效区域，重新框选可保持参考面与测量设置一致。
            probe.reset()
        elif key in (ord("p"), ord("P")):
            probe.enabled = not probe.enabled
            probe.reset()
        elif probe.enabled and key in (ord("r"), ord("R")):
            probe.reset()


def run_live_stereo(*, serial="", width=480, model_path=DEFAULT_MODEL, check_right=False):
    """打开指定 Gemini 305 并显示双目 RGB 和毫米 Z，退出后释放设备与窗口。"""
    ui_framework = getattr(cv2, "currentUIFramework", None)
    if ui_framework is not None and not ui_framework():
        raise RuntimeError("实时预览需要安装支持窗口的 OpenCV。")
    cv2.setNumThreads(1)
    session = create_session(model_path)
    try:
        # 读取器只保留最新一对同步帧，推理较慢时不会让待显示的旧帧积压。
        with open_latest_stereo(serial) as reader:
            preview(reader, session, width=width, check_right=check_right)
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default="", help="Gemini 305 序列号")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--check-right", action="store_true", help="启动时进行左右视差一致性检查")
    args = parser.parse_args()
    if args.width < 224:
        parser.error("--width 需至少 224 像素以显示双栏预览。")

    try:
        run_live_stereo(serial=args.serial, width=args.width, model_path=args.model, check_right=args.check_right)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Fast-FoundationStereo 预览失败：{error}", file=sys.stderr)
        sys.exit(1)
