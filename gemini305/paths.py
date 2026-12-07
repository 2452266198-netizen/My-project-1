"""本机 Gemini 305 工作目录与序列号索引。"""

import json
from numbers import Integral
from os import environ
from pathlib import Path


# 在导入时解析运行资源目录。用环境变量覆盖路径时，应先设置变量再导入本包。
DATA_DIR = Path(
    environ.get("GEMINI305_DATA_DIR", Path.home() / ".local/share/orbbec/gemini305")
).expanduser().resolve()
SDK_LIB = Path(
    environ.get("ORBBEC_SDK_LIB", Path.home() / ".local/opt/orbbec-2.10.6/opt/OrbbecSDK_v2.10.6/lib")
).expanduser().resolve()
DEFAULT_MODEL = DATA_DIR / "fast-foundationstereo/onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx"


def camera_labels():
    """读取编号文件，返回 {int 编号: str USB 序列号}。"""
    labels = json.loads((DATA_DIR / "depth-test/camera-labels.json").read_text(encoding="utf-8"))
    return {int(label): serial for label, serial in labels.items()}


def camera_serial(camera):
    """把整数编号解析为序列号。字符串原样传递，None 转为空字符串交给后端选设备。"""
    if camera is None:
        return ""
    if isinstance(camera, Integral):
        label = int(camera)
        try:
            return camera_labels()[label]
        except KeyError as error:
            raise ValueError(f"未知相机编号 {label}") from error
    if isinstance(camera, str):
        return camera
    raise TypeError("相机标识需要是编号、序列号或 None。")
