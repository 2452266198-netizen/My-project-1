"""录制 Gemini 305 原始帧、导出 RGB 图片，并离线生成 C-FFS 深度。"""

import argparse
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .capture import StereoPair, decode_yuyv, open_rgbd, open_stereo
from .paths import DEFAULT_MODEL, camera_serial
from .stereo import DEPTH_RANGE_MM, FastFoundationStereo


# 名称同时决定磁盘布局。所有的 YUYV 保持相机原始字节，Y16 保持小端计数。
STREAMS = {"rgbd": ("depth.y16", "color.yuyv"), "stereo": ("left.yuyv", "right.yuyv")}
CLOCK_FIELDS = {"rgbd": ("depth_us", "color_us"), "stereo": ("left_us", "right_us")}


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"写入图像失败：{path}")


@contextmanager
def _completed_directory(target):
    """先写临时目录，文件全部写完并关闭后才发布该段。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"输出路径已存在：{target}")
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as directory:
        draft = Path(directory) / "complete"
        draft.mkdir()
        yield draft
        draft.rename(target)


def _record_phase(directory, phase, stream, frames):
    """逐帧写原始负载和设备时钟。RGB-D 与双彩色各有独立的帧号。"""
    if phase == "rgbd":
        profile = asdict(stream.profile)
        serial = stream.profile.serial
    else:
        profile = {key: stream.calibration["left"][key] for key in ("width", "height", "fps")}
        serial = stream.serial
    with ExitStack() as files:
        raw_a, raw_b = [files.enter_context((directory / name).open("wb")) for name in STREAMS[phase]]
        timestamps = csv.writer(files.enter_context((directory / "timestamps.csv").open("w", newline="")))
        timestamps.writerow(("frame", *CLOCK_FIELDS[phase], "delta_us"))
        for index in range(frames):
            if phase == "rgbd":
                frame, stamp_a, stamp_b = stream.read()
                first, second = frame.raw, frame.color_yuyv
            else:
                pair = stream.read()
                first, second = pair.left_yuyv, pair.right_yuyv
                stamp_a, stamp_b = pair.left_timestamp_us, pair.right_timestamp_us
            first.tofile(raw_a)
            second.tofile(raw_b)
            timestamps.writerow((index, stamp_a, stamp_b, abs(stamp_a - stamp_b)))

    _json(directory / "calibration.json", stream.calibration)
    _json(directory / "metadata.json", {**profile, "serial": serial, "frames": frames, "phase": phase,
                                        "timestamp_clock": "device", "timestamp_unit": "microseconds"})


def _record(args):
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # Linux 支持锁住目录本身。进程退出时自动释放，录制中断后可以重用空目录。
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise FileExistsError(f"另一个进程正在写入此录制目录：{output}") from error
        _record_into(output, args)
    finally:
        os.close(directory_fd)


def _record_into(output, args):
    phases = ("rgbd", "stereo") if args.mode == "both" else (args.mode,)
    serial = args.camera
    if serial is not None and serial.isdecimal():
        serial = int(serial)
    serial = camera_serial(serial)
    existing = {path.name for path in output.iterdir()}
    if existing:
        if not args.resume:
            raise FileExistsError(f"录制目录已有内容：{output}。续录未完成的录制请加 --resume，或指定新目录。")
        if "recording.json" in existing:
            raise FileExistsError(f"录制已经完成：{output}")
        if existing != set(phases[:len(existing)]):
            raise ValueError("现有目录与所请求的录制模式不匹配，无法安全续录。")
        for phase in phases[:len(existing)]:
            serial = _check_recorded_phase(output / phase, phase, args.frames, serial)
            print(f"保留已完成的 {phase}，{args.frames} 帧。", flush=True)

    if args.mode == "both":
        print("静态对照要求两段使用同一场景。请保持相机和目标不动。", flush=True)

    # 两个 with 顺序执行。同一台 305 通过不同预设提供这两种帧组。
    for phase in phases:
        if phase in existing:
            continue
        print(f"录制 {phase}，{args.frames} 帧……", flush=True)
        opener = open_rgbd if phase == "rgbd" else open_stereo
        with _completed_directory(output / phase) as directory:
            with opener(serial) as stream:
                _record_phase(directory, phase, stream, args.frames)
                serial = stream.profile.serial if phase == "rgbd" else stream.serial

    _json(output / "recording.json", {"version": 1, "serial": serial, "phases": list(phases),
                                     "frames_per_phase": args.frames, "cross_phase_synchronized": False})
    print(f"录制完成：{output}")


def _metadata(phase_dir):
    return json.loads((phase_dir / "metadata.json").read_text(encoding="utf-8"))


def _check_recorded_phase(directory, phase, frames, serial):
    """续录前验证已完成的段与本次相机、帧数一致，源文件保持原样。"""
    meta = _metadata(directory)
    if meta["phase"] != phase or meta["frames"] != frames or (serial and meta["serial"] != serial):
        raise ValueError(f"现有 {phase} 的相机或帧数与本次录制不匹配。")
    expected_bytes = frames * meta["width"] * meta["height"] * 2
    if any((directory / name).stat().st_size != expected_bytes for name in STREAMS[phase]):
        raise ValueError(f"现有 {phase} 的原始数据不完整。")
    with (directory / "timestamps.csv").open(newline="") as timestamps:
        rows = list(csv.DictReader(timestamps))
    if len(rows) != frames or any(int(row["frame"]) != index for index, row in enumerate(rows)):
        raise ValueError(f"现有 {phase} 的帧号或时间戳不完整。")
    json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    return meta["serial"]


def _raw_frames(path, dimensions, dtype):
    """用内存映射按帧访问，先检查文件字节数，避免把截断的录制送入模型。"""
    expected = int(np.prod(dimensions)) * np.dtype(dtype).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"{path} 文件大小与录制配置不符，应为 {expected} 字节。")
    return np.memmap(path, mode="r", dtype=dtype, shape=dimensions)


def _indices(meta, start, count):
    end = meta["frames"] if count is None else min(meta["frames"], start + count)
    if start >= end:
        raise ValueError(f"起始帧 {start} 超出已录制的 {meta['frames']} 帧。")
    return range(start, end)


def _preview(path, result):
    near, far = DEPTH_RANGE_MM
    valid = np.isfinite(result.depth_mm)
    log_depth = np.log(np.where(valid, result.depth_mm, near) / near) / np.log(far / near)
    color = cv2.applyColorMap((np.clip(log_depth, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    color[~valid] = 0
    _png(path, cv2.hconcat((result.left_rectified_bgr, color)))


def _infer(args, *, session=None):
    phase_dir = args.recording.expanduser().resolve() / "stereo"
    meta = _metadata(phase_dir)
    indices = _indices(meta, args.start, args.count)
    w, h = meta["width"], meta["height"]
    left, right = [_raw_frames(phase_dir / name, (meta["frames"], h, w, 2), np.uint8)
                   for name in STREAMS["stereo"]]
    with (phase_dir / "timestamps.csv").open(newline="") as source:
        stamps = list(csv.DictReader(source))
    if len(stamps) != meta["frames"] or any(int(row["frame"]) != i for i, row in enumerate(stamps)):
        raise ValueError("双彩色时间戳数量或帧号与录制不符。")
    calibration = json.loads((phase_dir / "calibration.json").read_text(encoding="utf-8"))
    output = args.output.expanduser().resolve() if args.output else phase_dir.parent / "cffs"
    model_path = args.model.expanduser().resolve()
    with _completed_directory(output) as directory:
        model = FastFoundationStereo(calibration, width=args.width, model=model_path, session=session)
        out_w, out_h = model.size
        shape = (len(indices), out_h, out_w)
        depth = np.lib.format.open_memmap(directory / "depth_mm.npy", mode="w+", dtype=np.float32, shape=shape)
        disparity = np.lib.format.open_memmap(directory / "disparity_px.npy", mode="w+", dtype=np.float32, shape=shape)
        # 模型输出本来就在校正左目网格。保存同一帧的 RGB，供 RGB-D 下游逐像素使用。
        color = np.lib.format.open_memmap(directory / "left_rectified_rgb.npy", mode="w+", dtype=np.uint8,
                                          shape=(*shape, 3))
        with (directory / "frames.csv").open("w", newline="") as log:
            writer = csv.writer(log)
            writer.writerow(("output_frame", "source_frame", "left_us", "right_us", "delta_us",
                             "inference_ms", "valid_fraction"))
            for position, index in enumerate(indices):
                timestamp = stamps[index]
                left_us, right_us = (int(timestamp[key]) for key in CLOCK_FIELDS["stereo"])
                pair = StereoPair(left[index], right[index], left_us, right_us)
                result = model.predict_pair(pair, check_right=args.check_right)
                depth[position] = result.depth_mm
                disparity[position] = result.disparity_px
                color[position] = cv2.cvtColor(result.left_rectified_bgr, cv2.COLOR_BGR2RGB)
                writer.writerow((position, index, left_us, right_us, pair.timestamp_delta_us,
                                 round(result.inference_ms, 3), float(np.isfinite(result.depth_mm).mean())))
                if position == 0:
                    _preview(directory / "preview.png", result)
        depth.flush()
        disparity.flush()
        color.flush()
        _json(directory / "metadata.json", {
            "serial": meta["serial"], "model": str(model_path), "frames": len(indices),
            "size_wh": model.size, "coordinate_frame": "rectified_left_camera", "depth_unit": "mm",
            "color_file": "left_rectified_rgb.npy", "color_channel_order": "RGB",
            "disparity_unit": "inference_pixels", "depth_invalid": "NaN", "depth_range_mm": DEPTH_RANGE_MM,
            "left_right_check": args.check_right, "rectified_left_projection": model.projection.tolist(),
            "rectified_left_rotation": model.left_rotation.tolist(), "focal_baseline_px_mm": model.focal_baseline,
            "baseline_mm": model.baseline_mm,
        })
    print(f"离线推理完成：{len(indices)} 帧，{output}")


def _export_images(args):
    phase_dir = args.recording.expanduser().resolve() / args.phase
    meta = _metadata(phase_dir)
    indices = _indices(meta, args.start, args.count)
    w, h = meta["width"], meta["height"]
    output = args.output.expanduser().resolve() if args.output else phase_dir.parent / f"{args.phase}-png"
    with _completed_directory(output) as directory:
        for name in STREAMS[args.phase]:
            path = phase_dir / name
            is_depth = path.suffix == ".y16"
            shape = (meta["frames"], h, w) if is_depth else (meta["frames"], h, w, 2)
            frames = _raw_frames(path, shape, "<u2" if is_depth else np.uint8)
            for index in indices:
                image = frames[index] if is_depth else decode_yuyv(frames[index], w, h)
                _png(directory / f"{path.stem}_{index:06d}.png", image)
        _json(directory / "metadata.json", {**meta, "source_frame_start": indices.start,
                                             "source_frame_stop_exclusive": indices.stop, "frames": len(indices)})
    print(f"图片已导出：{output}")


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("应为正整数。")
    return value


def main():
    """解析子命令。只有 record 打开相机，只有 infer 加载模型。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="录制新目录，默认先原生 RGB-D，再左右双彩色")
    record.add_argument("output", type=Path)
    record.add_argument("--camera", help="现场编号或 USB 序列号。多台连接时显式指定")
    record.add_argument("--frames", type=_positive, default=120, help="每段帧数，默认 120")
    record.add_argument("--mode", choices=("both", "rgbd", "stereo"), default="both")
    record.add_argument("--resume", action="store_true", help="从上次中断的段继续录制，保留已完成的数据")
    record.set_defaults(action=_record)

    infer = commands.add_parser("infer", help="回放双彩色录制，输出 C-FFS 的深度与视差")
    infer.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    infer.add_argument("--width", type=_positive, default=480)
    infer.add_argument("--check-right", action="store_true", help="启用左右一致性检查，增加一次反向推理")
    infer.set_defaults(action=_infer)

    images = commands.add_parser("export", help="导出选定录制段的 PNG 图片，Y16 深度保留 16 位计数")
    images.add_argument("--phase", choices=tuple(STREAMS), default="stereo")
    images.set_defaults(action=_export_images)
    for playback in (infer, images):
        playback.add_argument("recording", type=Path)
        playback.add_argument("--output", type=Path)
        playback.add_argument("--start", type=int, default=0, help="源帧下标，从 0 开始")
        playback.add_argument("--count", type=_positive, help="最多处理多少帧，省略时处理到结尾")

    args = parser.parse_args()
    if getattr(args, "start", 0) < 0:
        parser.error("--start 不能为负数。")
    try:
        args.action(args)
    except KeyboardInterrupt:
        parser.exit(130, "已停止，已经完成的录制段保留。\n")
    except (OSError, EOFError, RuntimeError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"Gemini 305 操作失败：{error}\n")


if __name__ == "__main__":
    main()
