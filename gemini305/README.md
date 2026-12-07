# Gemini 305 测试接口

从仓库根目录运行测试脚本即可 `import gemini305`。本地相机采集需要 Orbbec SDK v2。普通离线分析只需要 NumPy 和 OpenCV。C‑FFS 推理需要可用的 NVIDIA CUDA 环境、PyTorch、ONNX Runtime GPU 和模型权重。

- [函数参考](API_GUIDE.md) 按功能、代码结构、输入输出和调用示例查阅。
- [Agent 阅读指南与规则](AGENTS.md) 包含实际启用推理前的显存、内存和交换区检查。

| 文件 | 用途 |
| --- | --- |
| `capture.py` | 原生深度、D2C RGB-D、左右双彩色和固定帧数采集 |
| `depth.py` | 小窗口测距、尺量基准换算、逐帧误差和整块平面统计 |
| `calibration.py` | 棋盘角点、RGB 位姿和双目极线校正 |
| `stereo.py` | Fast‑FoundationStereo 加载、复用、视差转毫米 |
| `record.py` | 原生 RGB-D、双彩色录制、离线 C‑FFS 推理和 PNG 导出 |
| `paths.py` | SDK、数据目录和设备编号到序列号的索引 |

## DOT 云端接手

目标是在 Gemini 305 单相机或双腕、1 m 内的室内操作中，用离线实验选出端到端延迟低且抓取区可信的深度方案。20–40 cm 重点看抓取和插放，70–100 cm 看粗定位。优先比较原生深度的传统后处理和 C‑FFS、LAS2‑H。可补充更轻的模型作为实时对照。

### 云端入口

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r gemini305/requirements.txt
python -m gemini305.record --help
python -m gemini305.mian_test --help
```

普通离线分析、标定和数据导出可以通过 CPU 运行。启动真实模型前，先按 [AGENTS.md](AGENTS.md) 核对显存、内存、交换区和实际换页。准备 CUDA 版 PyTorch、`onnxruntime-gpu`，从 [NVIDIA C‑FFS 官方模型卡](https://huggingface.co/nvidia/c-fast-foundationstereo) 获取对应权重。LAS2‑H 参考 [官方代码及权重](https://github.com/TomTomTommi/LiteAnyStereo)。从同一批双目数据回放各模型，优先以 480×300 为共同输入。

```bash
python -m gemini305.record infer /path/to/recording \
  --model /path/to/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx \
  --width 480 --count 30 --output /path/to/experiment/cffs
```

[Gemini 305 桌面导轨实录](https://github.com/2452266198-netizen/My-project-1/releases/tag/gemini305-desk01-sample-v1) 提供两段各 120 帧／对、1280×800 的脱敏数据。解压 `gemini305-desk01-public.tar.zst` 后，将上面命令的 `/path/to/recording` 换成 `desk-01-public`。包内 `masks.json` 给出各路保留区域，只在这些区域内部统计有效率和误差。两段分别采集，没有跨段同步与独立距离真值，适合验证回放、局部覆盖率、抖动和方法间差异。绝对误差和机械臂端到端延迟需用带独立参考的真机实验验证。

### 实验待办

1. 建立原生 Y16、RGB 引导滤波和 3×3 有效像素空间中值的基线。另测边缘约束去飞点、运动门控时域滤波以及小孔补全，保留补值与无效掩码，至少实现并测两种传统方法。
2. 平板在 20、37、70、100 cm 的已知参考位姿看毫米误差，另测红球、透明瓶后方的已知背景板和腕部接近时的遮挡。已有场景没有独立真值时，报告平面残差、抖动、覆盖率和相对差异。
3. 对比跨模式的像素前，把原生深度通过深度内参和深度到彩色外参反投影，再映射到 C‑FFS 的校正左目坐标系。核对静态场景一致性。两个预设的时间戳分段记录，运动测试需要独立重复轨迹。
4. 对照 C‑FFS、LAS2‑H，报告共同有效区毫米误差和全 ROI 有效率、透明物体读成背景的比例、P50/P95 处理延迟。在线的曝光到结果延迟与离线处理耗时分别记录。
5. 产出可复跑命令、逐帧指标和统一色标对照图，给出推荐方案与备选，并列出还要实拍的数据。生成结果、录制和权重保存到仓库外或本地忽略目录。

### 在有相机的 Ubuntu 上构建 SDK 后端

`ORBBEC_SDK_ROOT` 指向包含 SDK `include/` 与 `lib/` 的安装目录。代码使用 `GEMINI305_DATA_DIR` 找采集程序，使用 `ORBBEC_SDK_LIB` 作为 SDK 程序工作目录。启用相机前检查 Viewer 或其他采集进程的占用。

```bash
export ORBBEC_SDK_ROOT=/path/to/OrbbecSDK
export ORBBEC_SDK_LIB="$ORBBEC_SDK_ROOT/lib"
export GEMINI305_DATA_DIR="$HOME/.local/share/orbbec/gemini305"
cmake -S gemini305/sdk_backend -B gemini305/build -DORBBEC_SDK_ROOT="$ORBBEC_SDK_ROOT"
cmake --build gemini305/build
cmake --install gemini305/build --prefix "$GEMINI305_DATA_DIR"
```

编号表若由现场自行维护，应放在 `$GEMINI305_DATA_DIR/depth-test/camera-labels.json`。直接指定实际序列号或只接一台相机时可省去编号表。双彩色和 SDK RGB-D 按顺序录制，详细命令见 [录制和离线推理](#录制和离线推理)。

## 原生轴向深度

```python
from gemini305 import open_depth, roi_depth, summarize_readings

with open_depth(camera=3) as camera:
    profile = camera.profile
    point = (profile.width // 2, profile.height // 2)
    readings = [
        roi_depth(camera.read().raw, point, size=5, scale=profile.depth_scale_mm).z_mm
        for _ in range(30)
    ]

print(profile.serial, summarize_readings(readings))
```

收到独立的尺量值后，用 `reference_z_mm(尺量毫米, "glass")` 换算前盖玻璃基准，再作为 `summarize_readings(..., reference_mm=参考Z)` 的输入。结果包括有符号偏差、相对误差、绝对误差 P95 和最大相邻帧跳变。平面精度测试可以用 `capture_depth_batch` 取得整批 Y16，再按 ROI 用 `summarize_planar_roi` 统计。

实时入门示例用 `/usr/bin/python3 -m gemini305.mian_test --live`。左下显示启动或按 `R` 以来中心 5×5 ROI 的最小、最大和峰峰差，使用逐帧的有效深度中位数，单位为毫米。30 帧滑动中位数独立更新。右下显示 SDK 提供的 USB PID 和相机序列号。

## RGB 对齐

```python
from gemini305 import open_depth, roi_depth

with open_depth(camera=3, align_rgb=True) as camera:
    frame = camera.read()
    bgr = frame.color_bgr
    sdk_temporal = frame.temporal_depth_mm
    reading = roi_depth(frame.depth_mm, (640, 400))
```

`align_rgb=True` 时，像素坐标和轴向 Z 都在 RGB 相机坐标系。原生模式的 Z 在深度相机坐标系。传入 `camera` 的整数是现场编号，字符串是相机序列号。可用 `camera_labels()` 查看对应关系。`DepthFrame.raw` 是不做单位换算的 Y16。`depth_mm` 使用毫米，无效值是 NaN。

## Fast‑FoundationStereo

实际运行以下示例前，先完成 [推理资源检查](AGENTS.md#推理启动前的资源检查)。

入门脚本同时传入 `--stereo --live` 时，左栏持续显示校正左目 RGB，右栏显示同坐标的 C‑FFS 深度。点击任意一栏测量对应位置的 5×5 ROI。按 `C` 切换左右一致性检查，按 `Q` 或 `Esc` 退出。只传入 `--stereo` 时读取一对同步左右彩色并打印中心读数。实体相机同时只开启一种预设，测试前先退出 SDK 深度预览。

```bash
~/.local/share/orbbec/gemini305/fast-foundationstereo/venv/bin/python \
  -m gemini305.mian_test --stereo --live
```

### 平面探测

保持相机固定，按 `P`，在任意一栏拖框选取桌面或平板的一块平整区域。程序从松开鼠标时显示的深度帧拟合参考面，保留框内的主平面。点击其他位置，`Model Z` 显示该点附近 5×5 的实测中位数，`Plane Z` 显示该像素视线与参考面的交点 Z。`Normal error` 是实测点到参考面的有符号垂距，正值表示在平面后方，负值表示在平面前方。`Camera to plane` 是相机原点到平面的垂距，`Tilt` 是平面法向与光轴的夹角。框外点击会标明超出了参考区域，读数基于平面的延伸。

按 `R` 清除参考面，也可以重新拖框；按 `P` 退出。相机或靶面移动后应重新框选。参考面由当前画面拟合，读数用于观察与该平面的一致性；绝对测距精度需要外部真值。

```python
from gemini305 import FastFoundationStereo, open_stereo, roi_depth

with open_stereo(camera=3) as camera:
    calibration = camera.calibration
    pair = camera.read()

model = FastFoundationStereo(calibration, width=480)
width, height = model.size
result = model.predict_pair(pair, check_right=True)
reading = roi_depth(result.depth_mm, (width // 2, height // 2))
print(pair.timestamp_delta_us, reading.z_mm, result.inference_ms)
```

循环里复用同一个 `model`。模型 Z 在极线校正后的左目坐标系，`result.disparity_px` 使用推理尺寸的像素单位。双彩色与原生深度会争用同一台相机，先退出一个 `with` 再打开另一个。

实时测试可改用 `open_latest_stereo(camera=3)`，先通过 `reader.read_header()` 读取序列号与标定，再用 `reader.read()` 取最新同步帧。两者超时会返回 `None`，适合慢速推理或 UI 轮询。

## 录制和离线推理

从仓库根目录运行。录制前退出正在使用该相机的 Viewer 或深度预览。`--camera` 支持现场编号和序列号。只接一台时可省略。

```bash
/usr/bin/python3 -m gemini305.record record recordings/desk-01 --camera 3 --frames 120
/usr/bin/python3 -m gemini305.record export recordings/desk-01 --phase rgbd --count 3
/usr/bin/python3 -m gemini305.record export recordings/desk-01 --phase stereo --count 3
```

Gemini 305 用两种预设分别输出 RGB-D 与左右双彩色。默认先录原生 RGB-D，再切换到双彩色。静态对照时在两段录完前保持相机和场景不动。两段的帧号各自从 0 开始，`recording.json` 标明跨段未同步。运动场景可用 `--mode stereo` 单独录制双目，或者用 `--mode rgbd` 单独录制 SDK 深度和彩色。一段 120 帧的 1280×800 双流原始数据约占 469 MiB。

录制失败后，空目录可用原命令重试。如果已经写完一段，保持原相机、帧数和模式，追加 `--resume` 续录。续录只写缺失的一段，保留之前的数据。用于静态对照时，确认相机和靶面仍在原位。

- `rgbd/` 保存原生 `depth.y16`（小端 `uint16`，0 为无效）和同一 SDK 帧组的 `color.yuyv`。深度仍在原生深度相机的像素坐标系，各路内参及深度到彩色的外参在 `calibration.json`。`metadata.json` 记录 `depth_scale_mm`，原始计数乘比例得到毫米。
- `stereo/` 保存原始 `left.yuyv`、`right.yuyv` 和左右标定。两段在写入前均要求同组的设备时间戳差不超过 5 ms。每段的 `timestamps.csv` 记录两路设备时钟、帧号和时间差，单位为微秒。
- `export` 把彩色解码为 PNG。原始深度导出的 PNG 保留 `uint16` 计数。`--start` 使用从 0 开始的帧号，`--count` 指定最多处理多少帧。每次重跑可以用 `--output` 指定新输出目录。

离线推理前按 [资源检查](AGENTS.md#推理启动前的资源检查) 确认 GPU、内存和交换区。离线回放仅读磁盘。

```bash
~/.local/share/orbbec/gemini305/fast-foundationstereo/venv/bin/python \
  -m gemini305.record infer recordings/desk-01 --width 480 --count 10
```

结果在 `recordings/desk-01/cffs/`，包括 `depth_mm.npy`、`disparity_px.npy`、`left_rectified_rgb.npy`、`frames.csv`、坐标系元数据和第一帧预览。深度与视差的形状为 `(帧数, 高, 宽)`，RGB 的形状为 `(帧数, 高, 宽, 3)`。三者同帧、同像素坐标。模型深度是校正左目坐标系的毫米 Z，无效值是 `NaN`。`--check-right` 会额外做一次反向推理。比较 SDK 与 C‑FFS 的像素误差前，须先对齐坐标系，并用静态场景或独立参考验证匹配。

原生 RGB-D 录制使用独立的 SDK 可执行文件 `depth-test/capture_record_rgbd`，源码位于同目录的 `capture.cpp`。已有实时深度预览继续使用原来的 `capture`。录制后端根据设备工作模式识别双彩色，即使 SDK 将预设名显示为 `Custom`。录制原生 RGB-D 时会临时回到 `Default`，结束时恢复双彩色。

## 现有入口

原来的 `depth-test/estimate_depth.py`、`depth-test/measure.py`、`depth-test/evaluate_board.py` 以及 `fast-foundationstereo/preview_gemini305.py` 和 `run_gemini305.py` 继续从原位置启动，并调用本目录的公共实现。

SDK 二进制、权重和历史结果仍在 `~/.local/share/orbbec/gemini305/`。本目录的安装侧软链接让旧入口也能导入同一份源码。更换本机路径时可通过 `GEMINI305_DATA_DIR` 和 `ORBBEC_SDK_LIB` 指定 SDK 资源目录。
