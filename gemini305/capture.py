"""Orbbec SDK 的进程边界、帧协议与采集资源管理。

C++ 负责 USB 和相机预设，Python 按协商的帧头读取二进制负载。
"""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from io import BytesIO
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Condition, Event, Thread
from typing import BinaryIO

import numpy as np

from .paths import DATA_DIR, SDK_LIB, camera_serial


DEPTH_CAPTURE = DATA_DIR / "depth-test/capture"
RGBD_CAPTURE = DATA_DIR / "depth-test/capture_record_rgbd"
STEREO_CAPTURE = DATA_DIR / "gemini305_check"


@dataclass(frozen=True)
class DepthProfile:
    """一次采集的设备、尺寸、比例和坐标系。深度比例的单位为 mm/原始计数。"""

    serial: str
    firmware: str
    preset: str
    depth_work_mode: str
    width: int
    height: int
    fps: int
    depth_scale_mm: float
    depth_coordinate_frame: str
    sdk_temporal_available: bool
    product_id: int | None = None  # SDK USB PID。旧版帧头可能没有此字段。


def decode_yuyv(data, w, h):
    """把含 2×H×W 个 uint8 的 YUYV 数据转成 H×W×3 uint8 BGR 图。"""
    import cv2

    return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)


def depth_to_mm(raw, scale_mm):
    """用 SDK 比例把原始深度转为同形状的 float32 毫米数组，原始 0 转为 NaN。"""
    out = raw.astype(np.float32) * scale_mm
    out[raw == 0] = np.nan
    return out


@dataclass(frozen=True)
class DepthFrame:
    """一组深度帧及可用的时域深度、配对 RGB。原始数组是只读管道负载的视图。"""

    profile: DepthProfile
    raw: np.ndarray
    temporal_raw: np.ndarray | None
    color_yuyv: np.ndarray | None

    @property
    def depth_mm(self):
        """按需生成当前坐标系的 H×W 毫米图。"""
        return depth_to_mm(self.raw, self.profile.depth_scale_mm)

    @property
    def temporal_depth_mm(self):
        """返回 SDK 时域滤波后的毫米图。时域通道不可用时返回 None。"""
        if self.temporal_raw is None:
            return None
        return depth_to_mm(self.temporal_raw, self.profile.depth_scale_mm)

    @property
    def color_bgr(self):
        """解码 D2C 帧组的配对彩色帧。原生深度模式下为 None。"""
        if self.color_yuyv is None:
            return None
        return decode_yuyv(self.color_yuyv, self.profile.width, self.profile.height)


@dataclass(frozen=True)
class StereoPair:
    """同一台相机的一对 YUYV 帧，左右时间戳取自设备时钟，单位为微秒。"""

    left_yuyv: np.ndarray
    right_yuyv: np.ndarray
    left_timestamp_us: int
    right_timestamp_us: int

    @property
    def timestamp_delta_us(self):
        """返回左右时间戳的绝对差。"""
        return abs(self.left_timestamp_us - self.right_timestamp_us)

    @property
    def left_bgr(self):
        """按需解码原始左目帧，图像尚未做极线校正。"""
        h, w = self.left_yuyv.shape[:2]
        return decode_yuyv(self.left_yuyv, w, h)

    @property
    def right_bgr(self):
        """按需解码原始右目帧，图像尚未做极线校正。"""
        h, w = self.right_yuyv.shape[:2]
        return decode_yuyv(self.right_yuyv, w, h)


def read_depth_header(stream, *, require_native_rgbd=False):
    """从二进制流读取五行头，返回 (DepthProfile, count)。实时模式 count 为 0。"""
    serial, firmware, preset, mode = [stream.readline().decode().rstrip("\r\n") for _ in range(4)]
    fields = stream.readline().decode().split()
    if not serial or len(fields) < 5:
        raise RuntimeError("未收到有效的 SDK 深度流头。")
    w, h, fps, count = map(int, fields[:4])
    scale = float(fields[4])
    if min(w, h, fps) <= 0 or not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("SDK 返回了无效的深度流配置。")
    options = fields[5:]
    if require_native_rgbd and "native-rgbd-v1" not in options:
        raise RuntimeError("采集程序没有提供带时间戳的原生 RGB-D 协议。")
    product_id = next((int(value.removeprefix("pid=")) for value in options if value.startswith("pid=")), None)
    profile = DepthProfile(serial, firmware, preset, mode, w, h, fps, scale,
                           "rgb" if "d2c-yuyv" in options else "depth", "sdk-temporal" in options,
                           product_id=product_id)
    return profile, count


def read_depth_frame(stream, profile, *, native_color=False):
    """按帧头协商的通道读取一包深度数据，返回 DepthFrame。"""
    pixels = profile.width * profile.height
    frame_bytes = pixels * 2
    has_color = native_color or profile.depth_coordinate_frame == "rgb"
    temporal = profile.sdk_temporal_available
    # 深度和 YUYV 都是每像素 2 字节。包内依次是 Y16、可选时域 Y16、可选配对 YUYV。
    packet_size = frame_bytes * (1 + temporal + has_color)
    data = stream.read(packet_size)
    if len(data) != packet_size:
        raise RuntimeError("采集流结束，未收到完整的深度帧组。")
    shape = (profile.height, profile.width)
    # frombuffer 直接引用本次 read 返回的 bytes，保留小端布局，避免重复拷贝。
    raw = np.frombuffer(data, dtype="<u2", count=pixels).reshape(shape)
    filtered = None
    if temporal:
        filtered = np.frombuffer(data, dtype="<u2", count=pixels, offset=frame_bytes).reshape(shape)
    color = None
    if has_color:
        offset = frame_bytes * (1 + temporal)
        color = np.frombuffer(data, dtype=np.uint8, count=frame_bytes, offset=offset).reshape(*shape, 2)
    return DepthFrame(profile, raw, filtered, color)


def _read_calibration(stream):
    size = stream.readline()
    if not size:
        raise RuntimeError("未收到相机标定数据长度。")
    length = int(size)
    if length <= 0:
        raise RuntimeError("相机标定数据长度无效。")
    data = stream.read(length)
    if len(data) != length:
        raise RuntimeError("相机标定数据不完整。")
    return json.loads(data)


def read_stereo_header(stream):
    """读取序列号、JSON 字节数和标定负载，返回 (serial, calibration)。"""
    serial = stream.readline().decode().strip()
    if not serial:
        raise RuntimeError("未收到有效的双彩色流头。")
    return serial, _read_calibration(stream)


def read_stereo_pair(stream, calibration):
    """读时间戳行与两路 YUYV 负载。正常读到流末尾时抛出 EOFError。"""
    timestamps = stream.readline()
    if not timestamps:
        raise EOFError("Gemini 305 双彩色流已结束。")
    left_us, right_us = map(int, timestamps.split())
    left = calibration["left"]
    shape = (left["height"], left["width"], 2)
    count = shape[0] * shape[1] * shape[2]
    data = stream.read(count * 2)
    if len(data) != count * 2:
        raise RuntimeError("左右双目帧读取不完整。")
    left_yuyv = np.frombuffer(data, dtype=np.uint8, count=count).reshape(shape)
    right_yuyv = np.frombuffer(data, dtype=np.uint8, count=count, offset=count).reshape(shape)
    return StereoPair(left_yuyv, right_yuyv, left_us, right_us)


@dataclass
class DepthStream:
    """在 open_depth 的 with 范围内顺序读取深度帧。"""

    _pipe: BinaryIO
    profile: DepthProfile

    def read(self):
        """读取一组深度、可选的 SDK 时域深度和配对彩色。"""
        return read_depth_frame(self._pipe, self.profile)


@dataclass
class StereoStream:
    """在 open_stereo 的 with 范围内顺序读取双目帧。"""

    _pipe: BinaryIO
    serial: str
    calibration: dict

    def read(self):
        """读取一对带设备时间戳的左右彩色帧。"""
        return read_stereo_pair(self._pipe, self.calibration)


@dataclass
class RgbdStream:
    """同一 SDK FrameSet 的原生 Y16 和 RGB，两路仍各自在自己的坐标系。"""

    _pipe: BinaryIO
    profile: DepthProfile
    calibration: dict

    def read(self):
        """返回 (DepthFrame, depth_timestamp_us, color_timestamp_us)，断流时报错。"""
        fields = self._pipe.readline().split()
        if len(fields) != 2:
            raise RuntimeError("未收到原生 RGB-D 帧组的两个设备时间戳。")
        depth_us, color_us = map(int, fields)
        return read_depth_frame(self._pipe, self.profile, native_color=True), depth_us, color_us


class LatestStereoPair:
    """持续排空 SDK 管道，仅保留最新的一组完整帧。"""

    def __init__(self, pipe):
        self.ready = Condition()
        self.stop = Event()
        self.header = None
        self.packet = None
        self.finished = False
        self.error = None
        self.thread = Thread(target=self._drain, args=(pipe,), daemon=True)
        self.thread.start()

    def _drain(self, pipe):
        """工作线程持有管道，把完整帧写入单槽缓冲。"""
        try:
            serial, calibration = read_stereo_header(pipe)
            with self.ready:
                self.header = serial, calibration
                self.ready.notify_all()
            while not self.stop.is_set():
                pair = read_stereo_pair(pipe, calibration)
                with self.ready:
                    # 还没被消费的旧帧直接替换，让慢推理优先使用最新帧。
                    self.packet = pair
                    self.ready.notify_all()
        except EOFError:
            pass
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            self.error = error
        finally:
            with self.ready:
                self.finished = True
                self.ready.notify_all()
            pipe.close()

    def _wait(self, field, timeout):
        """条件变量等待字段就绪或生产线程结束。帧包读取后移出缓冲。"""
        with self.ready:
            self.ready.wait_for(lambda: getattr(self, field) is not None or self.finished, timeout=timeout)
            value = getattr(self, field)
            if self.finished and value is None:
                raise RuntimeError("Gemini 305 双彩色流已结束。") from self.error
            if field == "packet":
                self.packet = None
            return value

    def read_header(self, timeout=0.08):
        """返回 (serial, calibration)。在等待到期时返回 None。"""
        return self._wait("header", timeout)

    def read(self, timeout=0.08):
        """返回最新的一对帧。在等待到期时返回 None。"""
        return self._wait("packet", timeout)


@contextmanager
def capture_process(command, timeout):
    """运行 SDK 采集程序并交出 stdout，退出时先关管道再等子进程回收。"""
    # Ctrl+C 先交给 Python。关闭 stdout 后，采集程序有机会停止 SDK 并恢复预设。
    with subprocess.Popen(command, cwd=SDK_LIB, stdout=subprocess.PIPE, start_new_session=True) as capture:
        try:
            yield capture.stdout
        finally:
            capture.stdout.close()
            try:
                capture.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                capture.kill()
                capture.wait()
        if capture.returncode != 0:
            raise RuntimeError(f"Gemini 305 采集程序退出，状态 {capture.returncode}。")


@contextmanager
def open_depth(camera=None, *, align_rgb=False, temporal=True):
    """返回 DepthStream 上下文。temporal 控制原生模式，D2C 请求 SDK 时域输出。"""
    mode = "--stream-d2c" if align_rgb else ("--stream-temporal" if temporal else "--stream")
    with capture_process([str(DEPTH_CAPTURE), mode, camera_serial(camera)], timeout=8) as pipe:
        profile, _ = read_depth_header(pipe)
        yield DepthStream(pipe, profile)


@contextmanager
def open_rgbd(camera=None):
    """打开原生 RGB-D，使用当前深度预设，返回带标定和设备时间戳的 RgbdStream。"""
    with capture_process([str(RGBD_CAPTURE), "--stream-rgbd", camera_serial(camera)], timeout=8) as pipe:
        profile, _ = read_depth_header(pipe, require_native_rgbd=True)
        yield RgbdStream(pipe, profile, _read_calibration(pipe))


@contextmanager
def open_stereo(camera=None):
    """切换到双彩色流。退出 with 后，SDK 采集程序会恢复进入前的预设。"""
    with capture_process([str(STEREO_CAPTURE), "--stream", camera_serial(camera)], timeout=15) as pipe:
        serial, calibration = read_stereo_header(pipe)
        yield StereoStream(pipe, serial, calibration)


@contextmanager
def open_latest_stereo(camera=None):
    """用于实时测试，慢消费者会跳过旧帧，退出时恢复原相机预设。"""
    command = [str(STEREO_CAPTURE), "--stream", camera_serial(camera)]
    with subprocess.Popen(command, cwd=SDK_LIB, stdout=subprocess.PIPE) as capture:
        reader = LatestStereoPair(capture.stdout)
        try:
            yield reader
        finally:
            reader.stop.set()
            # 让工作线程先关管道，使 SDK 子进程有机会退出取流并恢复预设。
            try:
                capture.wait(timeout=15)
            except subprocess.TimeoutExpired:
                capture.terminate()
                try:
                    capture.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    capture.kill()
                    capture.wait()
                raise RuntimeError("双彩色采集超时退出，请检查相机预设。")
            reader.thread.join(timeout=1)
        if capture.returncode != 0:
            raise RuntimeError(f"双彩色采集程序退出，状态 {capture.returncode}。")


def capture_depth_batch(frames, camera=None):
    """采集原生 Y16 固定帧数，返回 (DepthProfile, N×H×W uint16)。"""
    if not 1 <= frames <= 300:
        raise ValueError("帧数范围为 1–300。")
    with TemporaryDirectory(prefix="gemini305-depth-") as directory:
        path = Path(directory) / "depth.raw"
        metadata = subprocess.check_output(
            [str(DEPTH_CAPTURE), str(path), str(frames), camera_serial(camera)],
            cwd=SDK_LIB, timeout=40,
        )
        profile, count = read_depth_header(BytesIO(metadata))
        if count != frames:
            raise RuntimeError(f"SDK 返回的帧数 {count} 与请求帧数 {frames} 不符。")
        raw = np.fromfile(path, dtype="<u2").reshape(count, profile.height, profile.width)
        return profile, raw


def capture_rgbd_scene(directory, frames=60):
    """保存原生 YUYV、Y16 与 camera.json，返回标定和采集元数据字典。"""
    if not 1 <= frames <= 300:
        raise ValueError("帧数范围为 1–300。")
    output = Path(directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("color.yuyv", "depth.y16", "camera.json"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    subprocess.run([str(DATA_DIR / "depth-test/capture_rgbd"), str(output), str(frames)],
                   cwd=SDK_LIB, timeout=45, check=True)
    return json.loads((output / "camera.json").read_text(encoding="utf-8"))
