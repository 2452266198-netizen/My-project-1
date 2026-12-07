"""Gemini 305 入门示例。--stereo 选用 C-FFS，--live 持续预览所选深度流。"""

import argparse
from collections import deque
from statistics import median

import cv2
import numpy as np

from gemini305 import FastFoundationStereo, open_depth, open_stereo, roi_depth
from gemini305.stereo_preview import run_live_stereo


ROI_SIZE = 5
DISPLAY_MAX_MM = 1000.0
WINDOW = "Gemini 305 Depth"
WINDOW_FRAMES = 30
HEADER_HEIGHT = 138
GUIDED_RADIUS = 4
GUIDED_EPS = 25.0
DELTA_DISPLAY_MM = 5.0


def measure_center(frame):
    """输入一帧深度，返回中心像素坐标与该位置的测量结果。"""
    profile = frame.profile
    # // 是整除。坐标写作 (x, y)，分别对应 NumPy 数组的列和行。
    center = (profile.width // 2, profile.height // 2)
    # raw 是二维 Y16 整数数组。对中心窗口的有效值取中位数，再乘比例换算成毫米。
    # 不足一半像素有效时，reading.z_mm 为 None。
    reading = roi_depth(frame.raw, center, size=ROI_SIZE, scale=profile.depth_scale_mm)
    return center, reading


def guided_depth(frame, guide=None):
    """对深度做引导滤波。未指定 guide 时使用深度图自身。"""
    depth_mm = frame.raw.astype(np.float32) * frame.profile.depth_scale_mm
    valid = frame.raw > 0
    if guide is None:
        guide = depth_mm
    # 同时滤波深度与有效掩码，再按权重归一化，减少无效 0 值带来的边缘偏差。
    source = cv2.merge((depth_mm, valid.astype(np.float32)))
    weighted_depth, weight = cv2.split(
        cv2.ximgproc.guidedFilter(guide, source, GUIDED_RADIUS, GUIDED_EPS)
    )
    supported = valid & (weight > 1e-3) & (weighted_depth > 0) & np.isfinite(weighted_depth)
    # 只更新原来有有效深度且滤波结果可用的位置，保留原图的深度空洞。
    np.divide(weighted_depth, weight, out=depth_mm, where=supported)
    return depth_mm


def guided_rgb_depth(frame):
    """使用彩色图做引导图，返回滤波后的 float32 毫米深度。"""
    # color_bgr 解码 D2C 帧组中同一时刻的 YUYV 彩色帧。
    color_bgr = frame.color_bgr
    if frame.profile.depth_coordinate_frame != "rgb" or color_bgr is None:
        raise RuntimeError("彩色引导滤波需要通过 open_depth(align_rgb=True) 读取对齐的 RGB-D 帧。")
    if color_bgr.shape[:2] != frame.raw.shape:
        raise RuntimeError("彩色图与对齐后的深度图尺寸不一致。")
    # 保留 BGR 的三个通道和 0～255 数值范围，显式用 float32 做引导。
    return guided_depth(frame, guide=color_bgr.astype(np.float32))


def depth_preview(depth, gray_scale, size):
    """按同一色标渲染两路深度，最近邻缩放仅用于窗口显示。"""
    display_depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
    gray = cv2.convertScaleAbs(display_depth, alpha=gray_scale)
    preview = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    preview[display_depth == 0] = 0
    return preview


def guided_delta_preview(raw, filtered_mm, scale_mm, size):
    """显示同一像素的滤波后减滤波前。红色为正，蓝色为负，灰色为零。"""
    raw_small = cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST)
    filtered_small = cv2.resize(filtered_mm, size, interpolation=cv2.INTER_NEAREST)
    valid = (raw_small > 0) & np.isfinite(filtered_small) & (filtered_small > 0)
    delta_mm = np.where(valid, filtered_small - raw_small.astype(np.float32) * scale_mm, 0.0)
    delta = np.clip(delta_mm / DELTA_DISPLAY_MM, -1.0, 1.0)
    red = np.maximum(delta, 0)
    blue = np.maximum(-delta, 0)
    # 在灰色和红、蓝之间线性插值。无效像素保持黑色。
    preview = cv2.merge((
        np.rint(128 + 127 * blue - 128 * red).astype(np.uint8),
        np.rint(128 * (1 - np.abs(delta))).astype(np.uint8),
        np.rint(128 + 127 * red - 128 * blue).astype(np.uint8),
    ))
    preview[~valid] = 0
    return preview


def camera_identity(profile):
    """把 SDK 帧头中的产品 ID 和序列号格式化为一行。"""
    # 04X 表示用大写十六进制显示，至少四位，缺位补 0。
    pid = f"0x{profile.product_id:04X}" if profile.product_id is not None else "--"
    return f"PID {pid}  |  SN {profile.serial}"


def measure_once(camera):
    """从已经启动的流中取一帧，打印相机配置和中心深度。"""
    frame = camera.read()
    profile = frame.profile
    center, reading = measure_center(frame)

    # f-string 把变量放进字符串。:.1f 表示保留一位小数。
    print(f"{camera_identity(profile)} | {profile.width}×{profile.height} @ {profile.fps} fps")
    if reading.z_mm is None:
        print(f"中心 {center} 有效深度不足（{reading.valid_pixels}/{ROI_SIZE**2} 像素）。")
    else:
        print(f"中心 {center} 的 Z = {reading.z_mm:.1f} mm（{reading.valid_pixels}/{ROI_SIZE**2} 像素有效）")


def preview_live(camera):
    """从同一帧生成原图和引导滤波图，按 Q 或 Esc 退出。"""
    # 每帧只保存一个中心深度值。达到 30 个元素后，append 会自动丢掉最旧的读数。
    center_readings = deque(maxlen=WINDOW_FRAMES)
    previous_window_z = None  # 上一次更新得到的 30 帧中位数。
    # 用两个变量统计从开窗或按 R 以来的有效读数，不需要保存所有历史帧。
    history_min_mm = None
    history_max_mm = None
    show_delta = False
    # 将 0～1000 mm 映射为 0～255，只用于窗口伪彩。实际测距仍使用原始 Y16 和 SDK 比例。
    profile = camera.profile
    identity_label = camera_identity(profile)  # 相机资料属于帧头，打开后读取一次即可。
    display_scale = 255 / DISPLAY_MAX_MM
    pane_size = (profile.width // 2, profile.height // 2)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, pane_size[0] * 2, pane_size[1] + HEADER_HEIGHT)
    try:
        while True:
            # read() 等待并读取下一帧。把循环放在同一个 with 内，整段预览只打开一次相机。
            frame = camera.read()
            center, reading = measure_center(frame)
            z_mm = reading.z_mm  # 当前这一帧的中心 5×5 ROI 中位数，单位毫米。
          #  if z_mm is not None:
          #      history_min_mm = z_mm if history_min_mm is None else min(history_min_mm, z_mm)
         #     history_max_mm = z_mm if history_max_mm is None else max(history_max_mm, z_mm)

            history_label = "History Z  min --  max --  span --"
            if history_min_mm is not None:
                history_label = (f"History Z  min {history_min_mm:.1f}  max {history_max_mm:.1f}  "
                                 f"span {history_max_mm - history_min_mm:.1f} mm")
            # 保留 None，确保窗口按实际读取的帧数滚动。计算中位数时再跳过无效读数。
            center_readings.append(z_mm)  # 队列满时自动丢弃最旧的读数。
            window_z = None

            if len(center_readings) < WINDOW_FRAMES:
                window_label = f"{WINDOW_FRAMES}-frame Z: collecting {len(center_readings)}/{WINDOW_FRAMES}"
            else:
                valid_readings = [z for z in center_readings if z is not None]
                if len(valid_readings) * 2 >= WINDOW_FRAMES:
                    window_z = median(valid_readings)#median() 计算中位数，自动忽略 None。
                window_text = f"{window_z:.1f} mm" if window_z is not None else "--"
                window_label = f"{WINDOW_FRAMES}-frame Z: {window_text} ({len(valid_readings)}/{WINDOW_FRAMES} valid)"
            if window_z is not None:
                history_min_mm = window_z if history_min_mm is None else min(history_min_mm, window_z)
                history_max_mm = window_z if history_max_mm is None else max(history_max_mm, window_z)
            # deque1 取上一轮中位数，deque2 取本轮中位数，正值表示距离减小。
            change_label = "Z change (prev - now): --"
            if previous_window_z is not None and previous_window_z > 0 and window_z is not None:
                change_pct = (previous_window_z - window_z) / previous_window_z * 100
                change_label = f"Z change (prev - now): {change_pct:+.2f}%"
            previous_window_z = window_z
            
            filtered_mm = guided_rgb_depth(frame)
            filtered_reading = roi_depth(filtered_mm, center, size=ROI_SIZE)
            preview = depth_preview(frame.raw, display_scale * profile.depth_scale_mm, pane_size)
            if show_delta:
                filtered_preview = guided_delta_preview(frame.raw, filtered_mm, profile.depth_scale_mm, pane_size)
            else:
                filtered_preview = depth_preview(filtered_mm, display_scale, pane_size)
            display_center = (center[0] * pane_size[0] // profile.width,
                              center[1] * pane_size[1] // profile.height)
            cv2.drawMarker(preview, display_center, (255, 255, 255), cv2.MARKER_CROSS, 20)
            cv2.drawMarker(filtered_preview, display_center, (255, 255, 255), cv2.MARKER_CROSS, 20)
            # 读数放在专用抬头区域，避免遮挡深度图。
            preview = cv2.copyMakeBorder(preview, HEADER_HEIGHT, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            filtered_preview = cv2.copyMakeBorder(filtered_preview, HEADER_HEIGHT, 0, 0, 0,
                                                  cv2.BORDER_CONSTANT, value=(20, 20, 20))
            #函数 cv2.drawMarker() 在图像上绘制标记。参数说明：
            #img:preview 类型numpy.ndarray 要标记的目标图
            #Position：center 要标记的中心目标点坐标
            #color:(255, 255, 255) 标记颜色
            #markerType:cv2.MARKER_CROSS 
            #markerSize:20 标记大小
            #-------------------------------------------------------
            # OpenCV 内置字体使用英文标签。上方注释和终端输出使用中文。

            z_text = f"{reading.z_mm:.1f} mm" if reading.z_mm is not None else "--"
            label = f"D2C Z: {z_text}  ({reading.valid_pixels}/{ROI_SIZE**2} px)"
            cv2.putText(preview, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2, cv2.LINE_AA)#putText() 在图像上绘制文本。参数说明：
            #img:preview 类型numpy.ndarray 要标记的目标图
            #text:label 要绘制的文本内容
            #org:(16, 32) 文本左下角的坐标
            #fontFace:cv2.FONT_HERSHEY_SIMPLEX 字体类型
            #fontScale:0.65 字体大小
            #color:(255, 255, 255) 文本颜色
            #thickness:2 文本线条粗细   
            cv2.putText(preview, window_label, (16, 62), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(preview, change_label, (16, 92), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(preview, history_label, (16, 122), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2, cv2.LINE_AA)
            filtered_text = f"{filtered_reading.z_mm:.1f} mm" if filtered_reading.z_mm is not None else "--"
            right_title = f"RGB-guided Z: {filtered_text}"
            right_details = f"radius={GUIDED_RADIUS}, eps={GUIDED_EPS:g}"
            if show_delta:
                center_delta = "--"
                if reading.z_mm is not None and filtered_reading.z_mm is not None:
                    center_delta = f"{filtered_reading.z_mm - reading.z_mm:+.2f} mm"
                right_title = f"Guided - D2C  |  Center: {center_delta}"
                right_details = f"Blue: nearer  |  Red: farther  |  Range +/-{DELTA_DISPLAY_MM:g} mm"
            cv2.putText(filtered_preview, right_title, (16, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(filtered_preview, right_details,
                        (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(filtered_preview, "D: difference  |  R: reset history  |  Q / Esc: exit", (16, 92),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(filtered_preview, identity_label, (16, 122),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, cv2.hconcat((preview, filtered_preview)))

            # waitKey 处理窗口更新与按键事件，& 0xFF 只保留键码的低 8 位。
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("d"), ord("D")):
                show_delta = not show_delta
            if key in (ord("r"), ord("R")):
                history_min_mm = history_max_mm = None
            # 点击窗口关闭按钮时，窗口可能已经被 OpenCV 销毁。
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        cv2.destroyAllWindows()


def measure_stereo_once():
    """用同步左右 RGB 和双目标定推理一帧，打印校正左目中心的毫米 Z。"""
    # with 负责打开和释放设备。只取一对帧时，保留数据后就可以先关闭相机。
    with open_stereo() as camera:
        serial = camera.serial
        calibration = camera.calibration  # 左右内参、畸变和左目到右目的外参。
        pair = camera.read()              # 一对同步的左、右 RGB 帧。

    # 初始化会计算极线校正映射并加载 C-FFS。处理多帧时，每台相机只建一次模型实例。
    model = FastFoundationStereo(calibration, width=480)
    result = model.predict_pair(pair)  # 解码、校正、预测视差，再按 fx * B / d 换成毫米 Z。

    # ROI 要使用模型输出的尺寸。depth_mm 已经是毫米，roi_depth 的默认 scale=1。
    height, width = result.depth_mm.shape
    center = (width // 2, height // 2)
    reading = roi_depth(result.depth_mm, center, size=ROI_SIZE)
    print(f"C-FFS | SN {serial} | {width}×{height} | 左右帧差 {pair.timestamp_delta_us} µs")
    depth_text = f"{reading.z_mm:.1f} mm" if reading.z_mm is not None else "--"
    print(f"中心 {center} 的 Z = {depth_text}（{reading.valid_pixels}/{ROI_SIZE**2} 像素有效）")
    print(f"ONNX 单次推理 {result.inference_ms:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # store_true 表示命令行提供 --live 时，args.live 为 True。
    parser.add_argument("--live", action="store_true", help="持续显示所选深度流")
    parser.add_argument("--stereo", action="store_true", help="用左右 RGB 和 C-FFS 估计深度")
    args = parser.parse_args()

    if args.stereo:
        if args.live:
            run_live_stereo()
        else:
            measure_stereo_once()
        return

    # 进入 with 时启动 SDK 采集程序，C++ 通过 pipeline.start(config) 打开深度流。
    # 实时模式需要 D2C 对齐的 RGB-D，单帧测量继续读取原生深度。退出 with 后释放相机。
    with open_depth(align_rgb=args.live, temporal=False) as camera:
        if args.live:
            preview_live(camera)
        else:
            measure_once(camera)


if __name__ == "__main__":
    # 通过 python -m gemini305.mian_test 运行时执行入口。被其他脚本导入时不启动相机。
    main()
