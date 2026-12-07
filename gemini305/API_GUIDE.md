# Gemini 305 函数参考

从 仓库根目录运行测试脚本。优先从 `gemini305` 导入公开接口，只有维护协议、校正或模型前后处理时才直接导入子模块。

## 数据流与约定

| 路径 | 处理顺序 | 深度坐标系 |
| --- | --- | --- |
| 原生深度 | Orbbec SDK Y16 → 深度比例换算 → ROI 统计 | 深度相机轴向 Z |
| D2C | 同步深度及颜色 → SDK 软件对齐 → 可选时域帧 → ROI 统计 | RGB 相机轴向 Z |
| 双目模型 | 同步左右彩色 → 极线校正 → ONNX 视差 → `fx·B/d` | 极线校正后的左目轴向 Z |

图像尺寸参数写作 `(宽, 高)`，数组形状写作 `(高, 宽)` 或 `(高, 宽, 通道)`。像素参数 `(x, y)` 分别对应列、行，NumPy 按 `image[y, x]` 访问。Y16 为小端无符号 16 位整数，其中 0 表示无效。换算后的深度是毫米图，无效值为 `NaN`。单个 ROI 读数不可用时为 `None`。设备时间戳使用微秒，推理耗时使用毫秒。

## 1. 采集和资源管理

| 函数功能 | 结构或语法 | 输入 → 输出 | 调用示例 |
| --- | --- | --- | --- |
| `camera_labels` 读取相机编号 | JSON 反序列化、字典推导式 | 本机编号文件 → `dict[int, str]` | `serial = camera_labels()[3]` |
| `open_depth` 启动原生深度或 RGB 对齐 | `@contextmanager`、`yield`、`try/finally` | 相机编号或序列号、`align_rgb`、`temporal` → `DepthStream` | `with open_depth(3, align_rgb=True) as camera: frame = camera.read()` |
| `DepthStream.read` 顺序读一组深度 | `dataclass` 储存管道和配置，`np.frombuffer` 解包 | SDK 管道 → `DepthFrame` | `frame = camera.read()` |
| `capture_depth_batch` 采集固定帧数 | 临时目录、`subprocess.check_output`、`reshape` | 1–300 帧、相机标识 → `(DepthProfile, Y16[N,H,W])` | `profile, raw = capture_depth_batch(30, camera=3)` |
| `capture_rgbd_scene` 保存一组原始 RGB-D | `Path`、`subprocess.run(check=True)`、JSON | 未包含同名采集文件的目录、帧数 → 采集元数据字典 | `meta = capture_rgbd_scene("captures/board-01", frames=60)` |
| `open_rgbd` 读取 SDK 原生深度和彩色 | `with` 管理子进程，读取带标定的原生帧头 | 相机标识 → `RgbdStream`。`read()` 返回 `(DepthFrame, 深度时间戳, 彩色时间戳)`，时间戳为设备微秒，帧组截断时报错 | `with open_rgbd(3) as camera: frame, depth_us, color_us = camera.read()` |
| `open_stereo` 读取同步左右彩色 | `with` 托管子进程，头部读取标定，退出后恢复预设 | 相机标识 → `StereoStream` | `with open_stereo(3) as camera: pair = camera.read()` |
| `StereoStream.read` 顺序读一对帧 | 元组解包时间戳，按字节数拆左右负载 | 管道及标定 → `StereoPair` | `print(pair.timestamp_delta_us)` |
| `open_latest_stereo` 启动实时取流 | `Thread` 生产、`Condition` 通知、`Event` 停止 | 相机标识 → 最新帧读取器 | `with open_latest_stereo(3) as reader: header = reader.read_header()` |
| 最新帧读取器 `read_header / read` 等待标定或帧 | `Condition.wait_for` 和单槽缓冲 | 超时秒数 → `(serial, calibration)` 或 `StereoPair`。等待超时返回 `None` | `pair = reader.read(timeout=0.2)` |
| `depth_to_mm` 换算原始深度 | `astype`、NumPy 广播与布尔掩码 | 任意形状 Y16、SDK 比例 → 同形状 float32 毫米图 | `z_mm = depth_to_mm(raw, profile.depth_scale_mm)` |

`camera` 接受整数编号、实际序列号字符串或 `None`。多台连接时显式指定相机。`temporal` 控制原生模式是否请求 SDK 时域帧。D2C 也请求时域输出，最终可用性以 `sdk_temporal_available` 为准。

- `DepthProfile` 记录设备、宽高、帧率、SDK 深度比例和当前轴向坐标系。`profile.product_id` 是 C++ 通过 `Device::getDeviceInfo()` 获得的 USB PID 整数，旧帧头缺少 `pid=` 时为 `None`。`profile.serial` 是设备序列号。得到 `camera.profile` 后就能读这两个字段，首次调用 `camera.read()` 前也可读取。
- `DepthFrame` 提供 `raw`、`temporal_raw`、`color_yuyv`。毫米图、时域毫米图和 BGR 图通过对应的 `@property` 按需转换。彩色或时域通道缺失时，对应属性返回 `None`。
- `StereoPair` 持有左右原始 YUYV，`left_bgr`、`right_bgr` 各自解码，`timestamp_delta_us` 返回两路设备时间戳的绝对差。当前 C++ 双目流只接受时间戳差不超过 5 ms 的帧组。
- 原始帧由不可变字节缓冲区构造，NumPy 视图只读。需要写入原始数组时先调用 `copy()`。`@dataclass(frozen=True)` 约束字段赋值，数组自身的可写性由底层存储决定。

`open_rgbd` 的 `frame.raw`、`frame.depth_mm` 仍以深度相机为坐标系，`frame.color_bgr` 来自该 SDK 帧组的彩色相机。`camera.calibration` 提供 `depth`、`color` 和 `depth_to_color`，平移为毫米。连续录制和离线处理的命令见 [录制和离线推理](README.md#录制和离线推理)。

### 协议调试函数

| 函数 | 结构与输入输出 | 模拟调用 |
| --- | --- | --- |
| `read_depth_header / read_depth_frame` | 从二进制流读五行配置并返回 `(profile, count)`。第五行的 `pid=` 为可选十进制 USB PID。再按通道顺序读 Y16、可选时域 Y16 和可选 YUYV，返回 `DepthFrame` | `profile, _ = read_depth_header(pipe)`，再调用 `read_depth_frame(pipe, profile)` |
| `read_stereo_header / read_stereo_pair` | 读序列号、标定 JSON 字节长度和负载，随后每组读取时间戳行、左 YUYV、右 YUYV | `serial, cal = read_stereo_header(pipe)`，再调用 `read_stereo_pair(pipe, cal)` |
| `decode_yuyv` | `reshape` 后调用 OpenCV YUY2 转换，返回 H×W×3 uint8 BGR | `bgr = decode_yuyv(frame.color_yuyv, profile.width, profile.height)` |
| `capture_process` | 用上下文管理 `Popen`、stdout 管道与退出超时 | `with capture_process(command, timeout=8) as pipe: ...` |
| `camera_serial` | 整数查编号映射，字符串原样传递，`None` 转为后端选相机的空字符串 | `serial = camera_serial(3)` |

帧负载不足时拒绝解码。顺序双目流读到尾部抛出 `EOFError`，实时读取器已终止且队列为空时抛出 `RuntimeError`。正常关闭应退出 `with`，让子进程停止取流。保留 `StereoPair` 等已读数据可以离开 `with` 后再计算。

## 2. 深度与误差

| 函数功能 | 结构或语法 | 输入 → 输出 | 调用示例 |
| --- | --- | --- | --- |
| `roi_depth` 求单帧小窗口中位数 | 二维切片、有限值掩码、`NamedTuple` | H×W、`(x,y)`、奇数边长、倍率 → `RoiDepth(z_mm, roi_xywh, valid_pixels)` | `r = roi_depth(frame.raw, (640, 400), size=5, scale=frame.profile.depth_scale_mm)` |
| `reference_z_mm` 处理尺量原点 | 条件分支、有限值检查 | 正毫米值和参考起点 → 轴向参考毫米值 | `truth = reference_z_mm(200.0, "glass")` 得到 203.95 mm |
| `summarize_readings` 比较逐帧深度 | 数组掩码、百分位数、相邻切片、字典更新 | 按帧序的毫米读数及可选参考 → 可序列化统计字典 | `report = summarize_readings([204.1, None, 204.4], reference_mm=truth)` |
| `summarize_planar_roi` 估计固定平面偏差 | N×H×W 布尔掩码、按轴取中位数与标准差 | 多帧毫米 ROI、同坐标系的平面参考 → 填充率、偏差与像素误差字典 | `report = summarize_planar_roi(z_mm[:, 380:421, 610:671], truth)` |

ROI 边缘处会移动整个窗口使其留在图内。窗口内至少一半像素有效才输出 ROI 中位数，5×5 对应至少 13 个像素。`summarize_readings` 同样要求至少一半有效帧才给整组中位数。相邻跳变只比较原始顺序中两帧都有效的相邻项。逐帧接口的 P95 绝对误差按有效 ROI 读数算，平面接口按所有有效 ROI 像素算。

基准和读数要来自同一坐标系。`"glass"` 只用于原生深度基准，加上 3.95 mm。`"depth-origin"` 和 `"rgb-origin"` 表示输入已从对应坐标原点沿该轴测量。模型结果使用极线校正后的左目坐标。

## 3. 标定与坐标变换

| 函数功能 | 结构或语法 | 输入 → 输出 | 调用示例 |
| --- | --- | --- | --- |
| `checkerboard_points` 建立棋盘三维点 | `np.mgrid`、切片、广播居中 | `(内角点列数, 行数)`、格距 mm → float64 `N×3` 棋盘点 | `points = checkerboard_points((11, 8), 15.0)` |
| `estimate_checkerboard_pose` 估计棋盘位姿 | 按畸变字段分派、角点检测、IPPE、LM 精化 | 原始 BGR 或灰度图、同路标定、内角点规格 → `(R, t_mm, corners_px, rms_px)` | `R, t, xy, rms = estimate_checkerboard_pose(image_bgr, meta["color"], pitch_mm=15.0)` |
| `rectify` 计算双目极线校正 | 解包左右内外参、`cv2.stereoRectify`、校正映射 | 双彩色标定与目标 `(宽, 高)` → `(maps, P_left, R_left, fx_times_B, baseline_mm)` | `maps, P, R1, fxB, B = rectify(camera.calibration, (480, 300))` |
| `intrinsics / camera_model` 解析两种标定格式 | 字典索引、模型编号检查、有理畸变系数排序 | 原生 RGB-D 或双彩色单路标定 → `(K, distortion)` | `K, d = intrinsics(meta["color"])` |
| `find_board_corners / get_pose` 分层处理棋盘位姿 | 灰度转化、检测失败后 CLAHE、角点序列统一、PnP 与重投影 | 图像、棋盘规格与内参 → 像素观测或棋盘位姿 | `R, t, xy, rms = get_pose(image_bgr, (11, 8), points, K, d)` |

棋盘位姿按 `P_camera = R @ P_board + t_mm` 使用。重投影 RMS 是像素误差，可用于观察角点拟合。双目标定中的外参方向是左目到右目，平移使用毫米。校正时保留左右顺序，`fx_times_B` 的单位为像素·毫米。

## 4. Fast-FoundationStereo

启动真实推理前执行 [AGENTS.md 的资源检查](AGENTS.md#推理启动前的资源检查)。只写测试时可向构造器注入模拟 session。

| 函数功能 | 结构或语法 | 输入 → 输出 | 调用示例 |
| --- | --- | --- | --- |
| `FastFoundationStereo(...)` 初始化双目模型 | 类、关键字参数、可选依赖注入、预计算映射 | 同一相机的双目标定、推理宽度、模型或 session → 可复用实例 | `model = FastFoundationStereo(cal, width=480, session=fake_session)` |
| `predict_pair` 推理一对同步帧 | 属性解码、委托给 `predict_images` | `StereoPair`、左右一致性开关 → `FastStereoResult` | `result = model.predict_pair(pair, check_right=True)` |
| `predict_images` 推理原始 BGR 双目图 | 映射重采样、可选交换加水平翻转、深度换算 | 同标定的两张 H×W×3 BGR → `FastStereoResult` | `result = model.predict_images(left_bgr, right_bgr)` |
| `create_session` 创建真实 CUDA 推理会话 | 局部导入、CUDA 库预加载、ORT Provider 校验 | ONNX 路径 → ORT Session | `session = create_session(model_path)` |
| `stereo_preview.run_live_stereo` 显示双目实时预览 | `with` 释放取流资源，`while` 读取最新帧，复用一次初始化的模型 | 可选序列号、推理宽度、ONNX 路径、左右检查开关 → 实时窗口中的校正左目 RGB 和毫米 Z。退出时关闭窗口，初始化或取流失败时抛出错误 | `python -m gemini305.mian_test --stereo --live` |
| `prepare / infer` 准备并运行 ONNX 输入 | BGR→RGB、归一化、向下和向右补边、维度置换、计时及裁回 | 已校正图像或 ORT Session → 输入张量，或 `(disparity_px, times_ms)` | `disp, elapsed = infer(session, left_rect, right_rect, repeats=1)` |
| `metric_depth` 把视差换成 Z | 广播、有效坐标掩码、可选反向视差插值 | 浮点视差 H×W、`fx·B`、可选反向视差 → 同形状毫米图 | `z_mm = metric_depth(disp, fxB)` |
| `plane.fit_depth_plane` 从深度矩形拟合参考面 | 有效像素掩码、反投影、三点 RANSAC、SVD 精化 | 校正左目的 H×W 毫米 Z、同尺寸的投影矩阵、`(x, y, w, h)` → `DepthPlane`。数据不足或主平面内点不足时抛出 `ValueError` | `plane = fit_depth_plane(result.depth_mm, model.projection, (140, 120, 40, 30))` |
| `plane.plane_depth_at` 计算点击处的平面 Z 和垂距 | 求射线和平面交点、单位法向点积 | `DepthPlane`、同一投影矩阵、像素 `(x, y)`、可选实测毫米 Z → `(预期 Z mm, 有符号垂距 mm)`。无有效交点或测量时对应项为 `None` | `z, offset = plane_depth_at(plane, model.projection, (180, 140), 205.0)` |

`FastStereoResult` 给出校正左目 BGR、模型轴向深度、像素视差、ORT 用时和是否做一致性检查。构造后在多帧循环中复用该实例。`check_right=True` 增加反向推理，对应点左右视差差值在 2 像素以内才保留。当前深度范围是 40–2000 mm。`inference_ms` 只计 ORT 调用，包括启用一致性检查时的两次调用，端到端时延需另测。

## 5. C++ SDK 后端

以下源文件位于 `~/.local/share/orbbec/gemini305/`。测试脚本优先走上面的 Python 接口，改流配置或二进制协议时再读 C++。

| 入口和功能 | 结构或语法 | 输入 → 输出 | 调用示例 |
| --- | --- | --- | --- |
| `depth-test/capture.cpp` 获取原生深度、SDK 时域帧和 D2C | `std::shared_ptr` 持有 SDK 对象，`Pipeline` 聚合帧，`Align::process` 做空间对齐，SDK `Filter::process` 处理时域帧 | 序列号与采集模式 → Y16 文件或帧管道。使用 `getValueScale()` 取得原始单位比例 | `open_depth(3, align_rgb=True)` 对应后端 `--stream-d2c` |
| `gemini305_check.cpp` 同步双彩色和导出标定 | `std::optional<StereoPair>` 表示本次有无合格帧对，异常处理及关闭管道用于恢复预设 | 序列号或导出路径 → 标定 JSON 与可选帧流或采样文件 | `open_stereo(3)` 对应后端 `--stream` |
| `depth-test/capture_rgbd.cpp` 采集两路原始数据和标定 | `Sensor::start` 注册 lambda 回调，`std::vector` 预分配负载，`std::atomic` 向主线程发布计数与错误状态 | 输出目录与深度帧数 → 原始彩色、原始深度、包含 Color→Depth 外参的 `camera.json` | `capture_rgbd_scene("captures/board-01", 60)` |

D2C 预览使用 SDK 的帧同步。原生 RGB-D 录制与双彩色取流可以在相邻 SDK 帧组中保留少量待配对帧，只有两路设备时间戳相差不超过 5 ms 才向 Python 交付一组。历史 RGB-D 批量工具用两个传感器各自的回调取样，彩色文件只保存少量抽样帧，相同文件下标无法作为逐帧同步依据。
