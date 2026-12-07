"""RGB 棋盘格位姿和双目极线校正。"""

import cv2
import numpy as np


def intrinsics(profile):
    """把原生 RGB-D camera.json 的单路配置转为 OpenCV 内参阵和畸变系数。"""
    matrix = np.array(
        [[profile["fx"], 0, profile["cx"]],
         [0, profile["fy"], profile["cy"]],
         [0, 0, 1]], dtype=np.float64,
    )
    if profile["distortion_model"] not in (0, 3, 4):
        raise ValueError("Unsupported camera distortion model")
    return matrix, np.array(profile["distortion"], dtype=np.float64)


def find_board_corners(image, size):
    """检测 (列数, 行数) 个内角点，返回 OpenCV N×1×2 像素数组。"""
    if image is None:
        raise ValueError("Missing checkerboard image")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCornersSB(gray, size, flags)
    if not found:
        # 只在原图检测失败时增强低对比度，保留正常场景的原始角点结果。
        smoothed = cv2.GaussianBlur(gray, (0, 0), 1.15)
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(smoothed)
        found, corners = cv2.findChessboardCornersSB(enhanced, size, flags)
    if not found:
        raise RuntimeError("Could not detect the full checkerboard")
    return corners


def get_pose(image, size, points, matrix, distortion):
    """用 IPPE 和 LM 求棋盘到相机的 R、t、像素观测与重投影 RMS。"""
    corners = find_board_corners(image, size)
    detected = corners.reshape(-1, 2).astype(np.float64)
    first = detected[0]
    last = detected[-1]
    # OpenCV 可能返回反向角点序列，统一为 (y, x) 较小的端点先行。
    if tuple(first[::-1]) > tuple(last[::-1]):
        detected = detected[::-1].copy()
    found, vector, position = cv2.solvePnP(points, detected, matrix, distortion,
                                          flags=cv2.SOLVEPNP_IPPE)
    if not found:
        raise RuntimeError("Could not solve planar RGB pose")
    vector, position = cv2.solvePnPRefineLM(points, detected, matrix, distortion, vector, position)
    predicted, _ = cv2.projectPoints(points, vector, position, matrix, distortion)
    error = np.linalg.norm(predicted.reshape(-1, 2) - detected, axis=1)
    rotation, _ = cv2.Rodrigues(vector)
    if position[2, 0] <= 0:
        raise RuntimeError("Checkerboard pose is behind the camera")
    return rotation, position[:, 0], detected, float(np.sqrt(np.mean(error**2)))


def camera_model(meta):
    """把双彩色标定字典转为 (K, distortion)，与原生 RGB-D 的字段格式区分。"""
    k = np.array([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]])
    distortion = meta["distortion"]
    if distortion["model_id"] == 0:
        return k, np.zeros(8)
    if distortion["model_id"] != 4:
        raise ValueError("该双目校正需要 SDK Brown-Conrady-K6 内参。")
    # OpenCV 的有理畸变顺序为 k1、k2、p1、p2、k3、k4、k5、k6。
    d = np.array([distortion[name] for name in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])
    return k, d


def rectify(calibration, size):
    """构建左右极线校正映射，size 为目标 (宽, 高)，外参平移使用毫米。"""
    left, right = calibration["left"], calibration["right"]
    sensor_size = (left["width"], left["height"])
    if sensor_size != (right["width"], right["height"]):
        raise ValueError("左右图尺寸必须一致。")
    kl, dl = camera_model(left)
    kr, dr = camera_model(right)
    transform = calibration["left_to_right"]
    rotation = np.asarray(transform["rotation"], dtype=np.float64)
    translation_mm = np.asarray(transform["translation_mm"], dtype=np.float64)
    # ZERO_DISPARITY 对齐校正后的主点，便于用正水平视差直接计算深度。
    rl, rr, pl, pr, _, _, _ = cv2.stereoRectify(
        kl, dl, kr, dr, sensor_size, rotation, translation_mm,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0, newImageSize=size,
    )
    if pr[0, 3] >= 0 or not np.isclose(pl[0, 2], pr[0, 2]):
        raise ValueError("双目校正结果与模型所需的正水平视差不一致。")
    maps = (
        cv2.initUndistortRectifyMap(kl, dl, rl, pl, size, cv2.CV_32FC1),
        cv2.initUndistortRectifyMap(kr, dr, rr, pr, size, cv2.CV_32FC1),
    )
    # P_right[0, 3] 为 -fx·B，负号取反后用于 Z = fx·B / disparity。
    return maps, pl, rl, -pr[0, 3], float(np.linalg.norm(translation_mm))


def checkerboard_points(pattern_size=(11, 8), pitch_mm=15.0):
    """生成以棋盘中心为原点的平面内角点，单位毫米。"""
    columns, rows = pattern_size
    if min(columns, rows) < 3 or not np.isfinite(pitch_mm) or pitch_mm <= 0:
        raise ValueError("需要正的格距和每边至少三个内角点。")
    points = np.zeros((columns * rows, 3), dtype=np.float64)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2)
    points[:, :2] -= (np.asarray(pattern_size) - 1) / 2
    return points * pitch_mm


def estimate_checkerboard_pose(image, camera_profile, *, pattern_size=(11, 8), pitch_mm=15.0):
    """返回棋盘到相机的 R、t_mm、检测像素和重投影 RMS 像素误差。"""
    points = checkerboard_points(pattern_size, pitch_mm)
    # 双彩色导出的畸变是字典，原生 RGB-D 采集文件用 OpenCV 排列的数组。
    matrix, distortion = (camera_model(camera_profile) if isinstance(camera_profile["distortion"], dict)
                          else intrinsics(camera_profile))
    return get_pose(image, pattern_size, points, matrix, distortion)
