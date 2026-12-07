#include <libobsensor/ObSensor.hpp>
#include "../pair_by_timestamp.hpp"

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
std::shared_ptr<ob::Device> openGemini305(const ob::Context &context, const std::string &serial) {
    const auto devices = context.queryDeviceList();
    int selected = -1;
    for (uint32_t i = 0; i < devices->getCount(); ++i) {
        if (devices->getVid(i) == 0x2bc5 && devices->getPid(i) == 0x0840 &&
            (serial.empty() || serial == devices->getSerialNumber(i))) {
            if (selected >= 0) {
                throw std::runtime_error("Multiple Gemini 305 cameras found; specify a serial number");
            }
            selected = static_cast<int>(i);
        }
    }
    if (selected < 0) {
        throw std::runtime_error("The requested USB Gemini 305 was not found");
    }
    return devices->getDevice(selected);
}

bool hasDepthSensor(const ob::Device &device) {
    const auto sensors = device.getSensorList();
    for (uint32_t i = 0; i < sensors->getCount(); ++i) {
        if (sensors->getSensorType(i) == OB_SENSOR_DEPTH) {
            return true;
        }
    }
    return false;
}

// 正常关闭和异常退出都尝试恢复预设。Pipeline 在守卫之后构造，因此先释放帧流。
struct PresetRestore {
    const ob::Context &context;
    std::shared_ptr<ob::Device> &device;
    std::string serial;
    std::string preset;

    void restore() {
        if (preset.empty()) {
            return;
        }
        if (!device) {
            device = openGemini305(context, serial);
        }
        device->loadPreset(preset.c_str());
        std::cerr << "Restored preset " << preset << '\n';
        preset.clear();
    }

    ~PresetRestore() {
        try {
            restore();
        } catch (const std::exception &error) {
            std::cerr << "Failed to restore preset: " << error.what() << '\n';
        }
    }
};

void writeCamera(std::ostream &out, const ob::VideoStreamProfile &profile) {
    const auto intr = profile.getIntrinsic();
    const auto dist = profile.getDistortion();
    out << "{\"width\":" << intr.width << ",\"height\":" << intr.height
        << ",\"fx\":" << intr.fx << ",\"fy\":" << intr.fy
        << ",\"cx\":" << intr.cx << ",\"cy\":" << intr.cy
        << ",\"distortion_model\":" << dist.model << ",\"distortion\":["
        << dist.k1 << ',' << dist.k2 << ',' << dist.p1 << ',' << dist.p2 << ','
        << dist.k3 << ',' << dist.k4 << ',' << dist.k5 << ',' << dist.k6 << "]}";
}

void writeRgbdCalibration(std::ostream &out, const ob::DepthFrame &depth, const ob::ColorFrame &color) {
    const auto depthProfile = depth.getStreamProfile()->as<ob::VideoStreamProfile>();
    const auto colorProfile = color.getStreamProfile()->as<ob::VideoStreamProfile>();
    const auto extrinsic = depthProfile->getExtrinsicTo(colorProfile);
    std::ostringstream json;
    json << std::setprecision(9) << "{\"depth\":";
    writeCamera(json, *depthProfile);
    json << ",\"color\":";
    writeCamera(json, *colorProfile);
    json << ",\"depth_to_color\":{\"rotation\":[";
    for (int row = 0; row < 3; ++row) {
        const auto *r = extrinsic.rot + row * 3;
        json << (row ? "," : "") << '[' << r[0] << ',' << r[1] << ',' << r[2] << ']';
    }
    json << "],\"translation_mm\":[" << extrinsic.trans[0] << ','
         << extrinsic.trans[1] << ',' << extrinsic.trans[2] << "]}}";
    const auto bytes = json.str();
    out << bytes.size() << '\n' << bytes;
}
}  // namespace

int main(int argc, char **argv) {
    const std::string option = argc > 1 ? argv[1] : "";
    const bool alignRgb = argc == 3 && option == "--stream-d2c";
    const bool nativeRgbd = argc == 3 && option == "--stream-rgbd";
    const bool temporalPreview = alignRgb || (argc == 3 && option == "--stream-temporal");
    const bool streaming = nativeRgbd || temporalPreview || (argc == 3 && option == "--stream");
    if (!streaming && argc != 4) {
        std::cerr << "Usage: capture RAW_FILE FRAME_COUNT SERIAL_OR_EMPTY\n"
                  << "       capture --stream SERIAL_OR_EMPTY\n"
                  << "       capture --stream-temporal SERIAL_OR_EMPTY\n"
                  << "       capture --stream-d2c SERIAL_OR_EMPTY\n"
                  << "       capture --stream-rgbd SERIAL_OR_EMPTY\n";
        return 2;
    }
    try {
        constexpr int width = 1280;
        constexpr int height = 800;
        constexpr int fps = 30;
        constexpr int warmupFrames = 30;
        const int frameCount = streaming ? 0 : std::stoi(argv[2]);
        if (!streaming && (frameCount <= 0 || frameCount > 300)) {
            throw std::runtime_error("Frame count must be between 1 and 300");
        }
        const std::string serial = argv[streaming ? 2 : 3];
        ob::Context::setLoggerSeverity(OB_LOG_SEVERITY_ERROR);
        ob::Context context;
        // queryDeviceList 枚举 SDK 可见设备。关闭网络枚举，用 USB VID/PID 和可选序列号筛选。
        context.enableNetDeviceEnumeration(false);
        auto device = openGemini305(context, serial);
        PresetRestore restore{context, device, {}, {}};
        const std::string originalPreset = device->getCurrentPresetName();
        const bool dualColorMode = nativeRgbd && std::string(device->getCurrentDepthWorkMode().name) == "Dual Color Streams";
        if (nativeRgbd && (dualColorMode || !hasDepthSensor(*device))) {
            restore.serial = device->getDeviceInfo()->getSerialNumber();
            // 固件切流中断时，实际传感器列表可能与 SDK 的预设名称不一致。
            if (dualColorMode) {
                restore.preset = "Dual Color Streams";
            } else if (originalPreset != "Default") {
                restore.preset = originalPreset;
            }
            std::cerr << "Selecting Default for native RGB-D, initial preset " << originalPreset << '\n';
            device->loadPreset("Default");
            device.reset();
            std::this_thread::sleep_for(std::chrono::seconds(3));
            device = openGemini305(context, restore.serial);
        }
        // 读取实际参与本次录制的设备信息、预设和深度模式。
        const auto info = device->getDeviceInfo();
        // PID 标识 USB 产品，序列号用于区分同型号的多台相机。
        const int productId = info->getPid();
        const std::string preset = device->getCurrentPresetName();
        const std::string mode = device->getCurrentDepthWorkMode().name;

        std::shared_ptr<ob::Filter> temporal;
        if (temporalPreview) {
            try {
                // 由 SDK 读取此设备的推荐滤波，并完成该设备所需的初始化。
                for (const auto &recommended : device->getSensor(OB_SENSOR_DEPTH)->createRecommendedFilters()) {
                    if (recommended->getName() == "TemporalFilter") {
                        // 单独创建对照使用的实例，避免更改原取流链上的自动处理。
                        auto filter = ob::FilterFactory::createFilter("TemporalFilter");
                        filter->setConfigValue("weight", recommended->getConfigValue("weight"));
                        filter->setConfigValue("diff_scale", recommended->getConfigValue("diff_scale"));
                        filter->enable(true);
                        temporal = std::move(filter);
                        break;
                    }
                }
                if (!temporal) {
                    std::cerr << "SDK TemporalFilter is absent from the device's recommended filters\n";
                }
            } catch (const std::exception &error) {
                std::cerr << "SDK TemporalFilter unavailable: " << error.what() << '\n';
            }
        }
        const bool sendTemporal = static_cast<bool>(temporal);
        constexpr auto frameBytes = width * height * sizeof(uint16_t);
        const std::vector<char> emptyTemporal(sendTemporal ? frameBytes : 0, 0);
        ob::Pipeline pipeline(device);
        auto config = std::make_shared<ob::Config>();
        // getStreamProfileList / getVideoStreamProfile 选取 1280×800 @ 30 的 Y16 深度流。
        // setAlignMode(ALIGN_DISABLE) 保留深度相机自身的像素坐标，enableStream 注册该流。
        config->setAlignMode(ALIGN_DISABLE);
        config->enableStream(pipeline.getStreamProfileList(OB_SENSOR_DEPTH)
                                 ->getVideoStreamProfile(width, height, OB_FORMAT_Y16, fps));
        std::unique_ptr<ob::Align> depthToColor;
        if (alignRgb || nativeRgbd) {
            config->enableStream(pipeline.getStreamProfileList(OB_SENSOR_COLOR)
                                     ->getVideoStreamProfile(width, height, OB_FORMAT_YUYV, fps));
            if (nativeRgbd) {
                // 启动时允许 SDK 交付部分帧组，写盘前再检查两帧的设备时间戳。
                config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ANY_SITUATION);
                pipeline.disableFrameSync();
            } else {
                config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ALL_TYPE_FRAME_REQUIRE);
                pipeline.enableFrameSync();
            }
        }
        if (alignRgb) {
            // 软件 D2C 用出厂内外参把深度点投影到彩色相机的像素平面。
            depthToColor = std::make_unique<ob::Align>(OB_STREAM_COLOR);
            depthToColor->setMatchTargetResolution(true);
            // 彩色预览使用带原始镜头畸变的 YUYV，因此投影也应用目标镜头的畸变。
            depthToColor->setConfigValue("TargetDistortion", 1);
            // 保留投影空洞，便于统计未经邻域补齐的覆盖率。
            depthToColor->setConfigValue("GapFillCopy", 0);
        }
        std::ofstream raw;
        if (streaming) {
            // 预览关闭时，写入已关闭的管道会失败。捕获失败以便调用 pipeline.stop()。
            std::signal(SIGPIPE, SIG_IGN);
        } else {
            raw.exceptions(std::ios::failbit | std::ios::badbit);
            raw.open(argv[1], std::ios::binary);
        }
        // Pipeline::start 按配置开始采集，后续通过 waitForFrameset 轮询帧集合。
        pipeline.start(config);

        const auto timeout = std::chrono::seconds(nativeRgbd ? 10 : (streaming ? 5 : 25));
        auto deadline = std::chrono::steady_clock::now() + timeout;
        int received = 0;
        float scale = 0;
        PairByTimestamp matcher;
        // 有限采集使用总超时。预览持续采集，有新深度帧时重置断流计时。
        while ((streaming || received < warmupFrames + frameCount) &&
               std::chrono::steady_clock::now() < deadline) {
            // 每次最多等 500 ms，用 FrameSet::getDepthFrame 取出深度帧。
            const auto frames = pipeline.waitForFrameset(500);
            if (!frames) {
                continue;
            }
            auto depth = frames->getDepthFrame();
            auto color = (alignRgb || nativeRgbd) ? frames->getColorFrame() : nullptr;
            if (nativeRgbd) {
                const auto pair = matcher.push(depth, color);
                if (!pair) {
                    continue;
                }
                depth = pair->first->as<ob::DepthFrame>();
                color = pair->second->as<ob::ColorFrame>();
            }
            if (!depth || ((alignRgb || nativeRgbd) && !color)) {
                continue;
            }
            if (color) {
                if (color->getWidth() != width || color->getHeight() != height ||
                    color->getFormat() != OB_FORMAT_YUYV || color->getDataSize() != frameBytes) {
                    throw std::runtime_error("Unexpected color frame layout");
                }
            }
            // 跳过前 30 帧，让设备出图稳定后再读数。
            if (received < warmupFrames) {
                if (streaming) {
                    deadline = std::chrono::steady_clock::now() + timeout;
                }
                ++received;
                continue;
            }
            if (depthToColor) {
                const auto aligned = depthToColor->process(frames);
                depth = aligned ? aligned->as<ob::FrameSet>()->getDepthFrame() : nullptr;
                if (!depth) {
                    continue;
                }
            }
            if (streaming) {
                deadline = std::chrono::steady_clock::now() + timeout;
            }
            // 校验尺寸、格式和字节数，后续才能将 getData 的缓冲区按 16 位深度像素解释。
            if (depth->getWidth() != width || depth->getHeight() != height ||
                depth->getFormat() != OB_FORMAT_Y16 ||
                depth->getDataSize() != frameBytes) {
                throw std::runtime_error("Unexpected depth frame layout");
            }
            // getValueScale() 的单位是毫米/原始单位，Z_mm = uint16 像素值 × frameScale。
            const float frameScale = depth->getValueScale();
            if (!std::isfinite(frameScale) || frameScale <= 0 ||
                (scale > 0 && frameScale != scale)) {
                throw std::runtime_error("Unexpected depth scale");
            }
            const auto *data = reinterpret_cast<const char *>(depth->getData());
            if (streaming) {
                // 按顺序输出未做时域滤波的深度、时域滤波结果（若有）、配对彩色（D2C 模式）。
                // 五行头记录设备、预设和帧配置。实时模式计数为 0，追加标记描述可选通道。
                if (scale == 0) {
                    std::cout << info->getSerialNumber() << '\n' << info->getFirmwareVersion() << '\n'
                              << preset << '\n' << mode << '\n'
                              << width << ' ' << height << ' ' << fps << " 0 "
                              << std::setprecision(9) << frameScale << " pid=" << productId;
                    if (temporalPreview) {
                        std::cout << (sendTemporal ? " sdk-temporal" : " temporal-unavailable");
                    }
                    if (alignRgb) {
                        std::cout << " d2c-yuyv";
                    }
                    if (nativeRgbd) {
                        std::cout << " native-rgbd-v1";
                    }
                    std::cout << '\n';
                    if (nativeRgbd) {
                        writeRgbdCalibration(std::cout, *depth, *color);
                    }
                }
                if (nativeRgbd) {
                    // 原生帧组的两个设备时间戳使用微秒，深度仍在深度相机坐标系。
                    std::cout << depth->getTimeStampUs() << ' ' << color->getTimeStampUs() << '\n';
                }
                std::cout.write(data, depth->getDataSize());
                if (!std::cout) {
                    break;
                }
                if (sendTemporal) {
                    const char *filteredData = emptyTemporal.data();
                    std::shared_ptr<ob::Frame> filtered;
                    if (temporal) {
                        try {
                            // SDK Filter::process 保有逐像素历史，实例在整个取流期间复用。
                            filtered = temporal->process(depth);
                            if (filtered) {
                                const auto output = filtered->as<ob::DepthFrame>();
                                if (output->getFormat() != OB_FORMAT_Y16 || output->getDataSize() != frameBytes ||
                                    output->getWidth() != width || output->getHeight() != height ||
                                    output->getValueScale() != frameScale) {
                                    throw std::runtime_error("Unexpected SDK TemporalFilter output layout");
                                }
                                filteredData = reinterpret_cast<const char *>(output->getData());
                            }
                        } catch (const std::exception &error) {
                            std::cerr << "SDK TemporalFilter stopped: " << error.what() << '\n';
                            temporal.reset();
                        }
                    }
                    // 滤波预热或失败时发送空深度帧，以保持两个通道的帧边界。
                    std::cout.write(filteredData, frameBytes);
                    if (!std::cout) {
                        break;
                    }
                }
                if (color) {
                    std::cout.write(reinterpret_cast<const char *>(color->getData()), color->getDataSize());
                    if (!std::cout) {
                        break;
                    }
                }
            } else {
                raw.write(data, depth->getDataSize());
                ++received;
            }
            scale = frameScale;
        }
        // stop 停止取流，释放相机给其他程序。
        pipeline.stop();
        restore.restore();
        if (streaming) {
            if (std::cout) {
                throw std::runtime_error("Timed out waiting for depth frames");
            }
            return 0;
        }
        raw.close();
        if (received != warmupFrames + frameCount) {
            throw std::runtime_error("Timed out collecting the requested depth frames");
        }
        std::cout << info->getSerialNumber() << '\n' << info->getFirmwareVersion() << '\n'
                  << preset << '\n' << mode << '\n'
                  << width << ' ' << height << ' ' << fps << ' ' << frameCount << ' '
                  << std::setprecision(9) << scale << " pid=" << productId << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
