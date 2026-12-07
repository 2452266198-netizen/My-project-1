# Gemini 305 Agent 阅读指南与规则

本文件适用于 `gemini305/`。项目的宿主机入口约定继续适用。

## 阅读顺序

1. 先读 [README.md](README.md)，确认任务涉及原生深度、D2C、棋盘格还是模型双目。
2. 读 [API_GUIDE.md](API_GUIDE.md)，核对函数的输入输出、坐标系、失败行为和调用示例。
3. 仅打开与任务相关的实现。入口导出在 `__init__.py`，资源和序列号在 `paths.py`，取流在 `capture.py`，测量在 `depth.py`，标定在 `calibration.py`，模型在 `stereo.py`。
4. 改到 SDK 行为或二进制协议时，再读安装目录下对应的 C++ 源文件。`~/.local/share/orbbec/gemini305/depth-test/capture.cpp` 负责原生深度、SDK 时域滤波和 D2C。`gemini305_check.cpp` 负责双彩色、标定导出和预设恢复。`depth-test/capture_rgbd.cpp` 负责历史 RGB-D 批量采集。安装目录的同名包软链接指向当前工作区的源码。

## 推理启动前的资源检查

在创建 CUDA `InferenceSession`、实例化未注入 session 的 `FastFoundationStereo`，或启动离线推理和实时预览之前，在实际运行的宿主机上执行以下只读检查。仅导入包、运行模拟 session 或重放已有数值结果时无需启动 GPU。

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv
free -h
swapon --show=NAME,TYPE,SIZE,USED,PRIO
vmstat 1 4
```

- 核对目标 GPU 的可用显存、现有推理实例和占用进程。多卡环境同时核对 `CUDA_VISIBLE_DEVICES` 与 GPU UUID，避免把逻辑设备编号当成宿主机编号。
- 查看 `free -h` 的 `Mem available` 与 `Swap used`，结合 `swapon` 确认交换区已用量和总量。`vmstat` 第一条数据是自启动以来的平均值，判断当前换页时看后续样本的 `si`、`so`。已有 swap 占用和正在持续换页应分别报告。
- 结合相同模型、分辨率、推理模式和并发数已有的显存峰值判断是否有余量。没有可参考的峰值时，只有在当前任务已授权实际推理、资源允许的情况下，才从单实例小输入试运行并核对加载、预热期间峰值。
- 显存或 RAM 余量不足、交换区逼近用满或持续换页时，先考虑降低输入分辨率、复用现有 session、减少并发或推迟本次推理。资源状态无法确认时先报告阻塞。保留其他会话的进程和系统交换区设置。
- 汇报实际使用的 GPU、输入尺寸、单向或左右一致性模式，以及资源限制对验证范围的影响。纯模型时间和包含采集、校正、显示的端到端帧率分别记录。

## 修改和验证约定

- 修改前核对公开接口、旧 CLI 和用户已有文件。改变帧格式、字段、坐标系或默认行为时，同时更新协议读写两端与文档。Python 侧修改不应要求用户重新编译无关的 SDK 程序。
- 测距时记录序列号、尺寸、帧数、ROI、深度比例和坐标系。区分原始深度、D2C、SDK 时域滤波和模型结果。保留掉帧、无效像素与 NaN。绝对误差使用同坐标系的独立基准。
- 优先使用 `with open_depth(...)`、`with open_rgbd(...)`、`with open_stereo(...)` 或 `with open_latest_stereo(...)`，让管道与设备预设在离开上下文时回收。先核对相机占用与进程归属。同一设备的双彩色与 RGB-D 按顺序使用，录制两段的帧号与时间戳不可作为跨段同步依据。
- 代码整理、写文档或验证模拟数据时，用历史帧和模拟 session。实际打开相机、切换预设、启动模型或改动系统资源设置需属于当前用户授权的任务。保留以前的标定、测量文件和模型。
- 校验优先覆盖导入、函数输入输出、无效值、帧头与负载、异常时资源回收和旧 CLI。硬件、GPU、历史回放和模拟测试分别说明，记录实际验证过的范围。
- 新增或修改公开函数时，补齐功能、输入输出、单位与失败约定，以及可运行的调用示例。对 `with`、`yield`、条件变量、NumPy 掩码和坐标变换等关键结构解释其作用。
