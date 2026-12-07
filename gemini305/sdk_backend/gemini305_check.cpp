// 检查 Gemini 305 的左右彩色流，并把 SDK 提供的出厂标定参数导出为 JSON。
// OUTPUT.json [PAIR_DIRECTORY] 用于导出，--stream [SERIAL] 用于持续发送配对帧。
#include <libobsensor/ObSensor.hpp>
#include "pair_by_timestamp.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
// 左右两路使用相同的分辨率和帧率，每路至少收到 frameTarget 帧。
constexpr int width = 1280;
constexpr int height = 800;
constexpr int fps = 30;
constexpr int frameTarget = 30;
constexpr char stereoPreset[] = "Dual Color Streams";

std::shared_ptr<ob::Device> openGemini305(const ob::Context &context, const std::string &serial) {
    // 按 USB 厂商 ID、产品 ID 和可选序列号查找相机。
    auto devices = context.queryDeviceList();
    for (uint32_t index = 0; index < devices->getCount(); ++index) {
        if (devices->getVid(index) == 0x2bc5 && devices->getPid(index) == 0x0840 &&
            (serial.empty() || serial == devices->getSerialNumber(index))) {
            return devices->getDevice(index);
        }
    }
    throw std::runtime_error("USB Gemini 305 (2bc5:0840) not found");
}

void writeCamera(std::ostream &out, const ob::VideoStreamProfile &profile) {
    // 读取该视频配置对应的内参和畸变。fx、fy 为焦距，cx、cy 为主点坐标，单位均为像素。
    // model_id 标识 SDK 的畸变模型，k1–k6 为径向系数，p1、p2 为切向系数。
    const auto intrinsics = profile.getIntrinsic();
    const auto distortion = profile.getDistortion();
    if (!std::isfinite(intrinsics.fx) || !std::isfinite(intrinsics.fy) ||
        intrinsics.fx <= 0 || intrinsics.fy <= 0) {
        throw std::runtime_error("Invalid focal length returned by the SDK");
    }
    out << "{\"width\": " << intrinsics.width << ", \"height\": " << intrinsics.height
        << ", \"fps\": " << profile.getFps()
        << ", \"fx\": " << intrinsics.fx << ", \"fy\": " << intrinsics.fy
        << ", \"cx\": " << intrinsics.cx << ", \"cy\": " << intrinsics.cy
        << ", \"distortion\": {\"model_id\": " << distortion.model
        << ", \"k1\": " << distortion.k1 << ", \"k2\": " << distortion.k2
        << ", \"k3\": " << distortion.k3 << ", \"k4\": " << distortion.k4
        << ", \"k5\": " << distortion.k5 << ", \"k6\": " << distortion.k6
        << ", \"p1\": " << distortion.p1 << ", \"p2\": " << distortion.p2 << "}}";
}

void writeIntrinsics(std::ostream &out, const ob::VideoStreamProfile &left,
                     const std::shared_ptr<ob::VideoStreamProfile> &right) {
    // 读取左彩色相机到右彩色相机的变换。列向量按 P_right = R * P_left + t 转换，t 的单位为毫米。
    const auto extrinsics = left.getExtrinsicTo(right);
    out << std::setprecision(9) << "{\n  \"left\": ";
    writeCamera(out, left);
    out << ",\n  \"right\": ";
    writeCamera(out, *right);
    out << ",\n  \"left_to_right\": {\n    \"rotation\": [";
    // 将 SDK 返回的 9 个旋转矩阵元素按三行写入 JSON。
    for (int row = 0; row < 3; ++row) {
        const auto *values = extrinsics.rot + row * 3;
        out << (row ? ", " : "") << '[' << values[0] << ", " << values[1]
            << ", " << values[2] << ']';
    }
    out << "],\n    \"translation_mm\": [" << extrinsics.trans[0] << ", "
        << extrinsics.trans[1] << ", " << extrinsics.trans[2] << "]\n  }\n}\n";
}

void checkStereo(const std::shared_ptr<ob::Device> &device, const std::string &output) {
    // SDK 回调更新非空帧计数，主线程用原子变量读取两路进度。
    std::atomic<int> leftFrames{0};
    std::atomic<int> rightFrames{0};
    // 双彩色预设暴露左右 COLOR 传感器，两路使用 YUYV 格式。
    auto leftSensor = device->getSensor(OB_SENSOR_COLOR_LEFT);
    auto rightSensor = device->getSensor(OB_SENSOR_COLOR_RIGHT);
    auto left = leftSensor->getStreamProfileList()
                    ->getVideoStreamProfile(width, height, OB_FORMAT_YUYV, fps);
    auto right = rightSensor->getStreamProfileList()
                     ->getVideoStreamProfile(width, height, OB_FORMAT_YUYV, fps);

    leftSensor->start(left, [&](const std::shared_ptr<ob::Frame> &frame) {
        if (frame && frame->getDataSize()) {
            ++leftFrames;
        }
    });
    try {
        rightSensor->start(right, [&](const std::shared_ptr<ob::Frame> &frame) {
            if (frame && frame->getDataSize()) {
                ++rightFrames;
            }
        });
    } catch (...) {
        // 右路启动失败时，先停止已经启动的左路，再把异常交给上层。
        leftSensor->stop();
        throw;
    }

    // 最多等待 6 秒。两路都达到帧数门槛才导出标定参数，帧数据只用于出图检查。
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);
    while ((leftFrames < frameTarget || rightFrames < frameTarget) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    rightSensor->stop();
    leftSensor->stop();
    std::cout << "Left: " << leftFrames << " frames, right: " << rightFrames
              << " frames, both " << width << 'x' << height << '@' << fps << '\n';
    if (leftFrames < frameTarget || rightFrames < frameTarget) {
        throw std::runtime_error("Dual Color Streams did not produce enough frames");
    }
    std::ofstream out(output);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    writeIntrinsics(out, *left, right);
    out.close();
}

void startStereoPipeline(ob::Pipeline &pipeline) {
    auto config = std::make_shared<ob::Config>();
    config->enableStream(pipeline.getStreamProfileList(OB_SENSOR_COLOR_LEFT)
                            ->getVideoStreamProfile(width, height, OB_FORMAT_YUYV, fps));
    config->enableStream(pipeline.getStreamProfileList(OB_SENSOR_COLOR_RIGHT)
                            ->getVideoStreamProfile(width, height, OB_FORMAT_YUYV, fps));
    // 切换预设后 SDK 可能先交付单路帧。允许启动期的部分帧组，随后按设备时间戳验配对。
    config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ANY_SITUATION);
    pipeline.disableFrameSync();
    pipeline.start(config);
}

struct StereoPair {
    std::shared_ptr<ob::VideoFrame> left;
    std::shared_ptr<ob::VideoFrame> right;
    uint64_t delta;
};

std::optional<StereoPair> readStereoPair(ob::Pipeline &pipeline, PairByTimestamp &matcher, int &warmup) {
    // 同一 FrameSet 可以只有一路，或包含相邻两次曝光。持续积累再按设备时间戳配对。
    const auto frames = pipeline.waitForFrameset(500);
    if (!frames) {
        return std::nullopt;
    }
    const auto pair = matcher.push(frames->getFrame(OB_FRAME_COLOR_LEFT), frames->getFrame(OB_FRAME_COLOR_RIGHT));
    if (!pair) {
        return std::nullopt;
    }
    if (warmup < frameTarget) {
        ++warmup;
        return std::nullopt;
    }
    return StereoPair{pair->first->as<ob::VideoFrame>(), pair->second->as<ob::VideoFrame>(), pair->deltaUs};
}

void writeStereoFrame(std::ostream &out, const ob::VideoFrame &frame) {
    if (frame.getFormat() != OB_FORMAT_YUYV || frame.getWidth() != width ||
        frame.getHeight() != height || frame.getDataSize() != width * height * 2) {
        throw std::runtime_error("Unexpected stereo color frame layout");
    }
    out.write(reinterpret_cast<const char *>(frame.getData()), frame.getDataSize());
}

void saveStereoPair(const std::shared_ptr<ob::Device> &device, const std::string &output,
                    const std::filesystem::path &directory) {
    ob::Pipeline pipeline(device);
    startStereoPipeline(pipeline);
    std::optional<StereoPair> stereo;
    int warmup = 0;
    PairByTimestamp matcher;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        stereo = readStereoPair(pipeline, matcher, warmup);
        if (stereo) {
            break;
        }
    }
    pipeline.stop();
    if (!stereo) {
        throw std::runtime_error("No complete stereo pair within the 5 ms timestamp tolerance");
    }
    const auto &left = *stereo->left;
    const auto &right = *stereo->right;
    std::ofstream calibration(output);
    calibration.exceptions(std::ios::failbit | std::ios::badbit);
    writeIntrinsics(calibration, *left.getStreamProfile()->as<ob::VideoStreamProfile>(),
                    right.getStreamProfile()->as<ob::VideoStreamProfile>());
    calibration.close();

    // 原始 YUYV 帧无损写入。后续以刚采集的同一组标定参数做极线校正。
    const auto writeFrame = [&](const char *name, const ob::VideoFrame &frame) {
        std::ofstream raw(directory / name, std::ios::binary);
        raw.exceptions(std::ios::failbit | std::ios::badbit);
        writeStereoFrame(raw, frame);
        raw.close();
    };
    writeFrame("left.yuyv", left);
    writeFrame("right.yuyv", right);
    std::ofstream pair(directory / "stereo-pair.json");
    pair.exceptions(std::ios::failbit | std::ios::badbit);
    pair << "{\n  \"serial\": " << std::quoted(device->getDeviceInfo()->getSerialNumber())
         << ",\n  \"left_timestamp_us\": " << left.getTimeStampUs()
         << ",\n  \"right_timestamp_us\": " << right.getTimeStampUs()
         << ",\n  \"timestamp_delta_us\": " << stereo->delta << "\n}\n";
    pair.close();
    std::cout << "Stereo timestamp delta: " << stereo->delta << " us" << std::endl;
}

void streamStereo(const std::shared_ptr<ob::Device> &device) {
    // 预览关闭后，管道写入失败，退出循环并恢复原来的相机预设。
    std::signal(SIGPIPE, SIG_IGN);
    ob::Pipeline pipeline(device);
    startStereoPipeline(pipeline);
    const auto timeout = std::chrono::seconds(10);
    auto deadline = std::chrono::steady_clock::now() + timeout;
    int warmup = 0;
    PairByTimestamp matcher;
    bool wroteHeader = false;
    while (std::cout && std::chrono::steady_clock::now() < deadline) {
        const auto stereo = readStereoPair(pipeline, matcher, warmup);
        if (!stereo) {
            continue;
        }
        const auto &left = *stereo->left;
        const auto &right = *stereo->right;
        if (!wroteHeader) {
            std::ostringstream calibration;
            writeIntrinsics(calibration, *left.getStreamProfile()->as<ob::VideoStreamProfile>(),
                            right.getStreamProfile()->as<ob::VideoStreamProfile>());
            const auto header = calibration.str();
            // 标定允许换行，所以用字节数分隔区块。stdout 专用于传输，日志走 stderr。
            std::cout << device->getDeviceInfo()->getSerialNumber() << '\n' << header.size() << '\n' << header;
            wroteHeader = true;
        }
        // 每包按时间戳行、左帧、右帧的顺序输出。
        std::cout << left.getTimeStampUs() << ' ' << right.getTimeStampUs() << '\n';
        writeStereoFrame(std::cout, left);
        writeStereoFrame(std::cout, right);
        deadline = std::chrono::steady_clock::now() + timeout;
    }
    pipeline.stop();
    if (std::cout) {
        throw std::runtime_error("Timed out waiting for synchronized stereo frames");
    }
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: gemini305_check OUTPUT.json [PAIR_DIRECTORY]\n"
                  << "       gemini305_check --stream [SERIAL]\n";
        return 2;
    }
    try {
        const bool streaming = std::string(argv[1]) == "--stream";
        const std::string serial = streaming && argc == 3 ? argv[2] : "";
        auto &log = streaming ? std::cerr : std::cout;
        ob::Context::setLoggerSeverity(OB_LOG_SEVERITY_ERROR);
        ob::Context context;
        context.enableNetDeviceEnumeration(false);
        auto device = openGemini305(context, serial);
        const auto info = device->getDeviceInfo();
        const std::string openedSerial = info->getSerialNumber();
        // 记下设备原来的预设，供检查结束后恢复。
        const std::string originalPreset = device->getCurrentPresetName();
        // 此机固件可能把双彩色预设名称显示成 Custom，实际工作模式仍是 Dual Color Streams。
        const bool switchedPreset = std::string(device->getCurrentDepthWorkMode().name) != stereoPreset;
        log << info->getName() << ", firmware " << info->getFirmwareVersion()
            << ", initial preset " << originalPreset << std::endl;
        try {
            if (switchedPreset) {
                device->loadPreset(stereoPreset);
                // 切换预设后释放设备句柄，等待固件更新流配置，再重新打开设备。
                device.reset();
                std::this_thread::sleep_for(std::chrono::seconds(3));
                device = openGemini305(context, openedSerial);
            }
            log << "Active preset " << device->getCurrentPresetName() << std::endl;
            if (streaming) {
                streamStereo(device);
            } else if (argc == 3) {
                saveStereoPair(device, argv[1], argv[2]);
            } else {
                checkStereo(device, argv[1]);
            }
        } catch (...) {
            // 检查失败也尝试恢复预设，并保留触发失败的原始异常。
            try {
                if (switchedPreset) {
                    if (!device) {
                        device = openGemini305(context, openedSerial);
                    }
                    device->loadPreset(originalPreset.c_str());
                }
            } catch (const std::exception &error) {
                std::cerr << "Failed to restore preset: " << error.what() << '\n';
            }
            throw;
        }
        if (switchedPreset) {
            device->loadPreset(originalPreset.c_str());
            log << "Restored preset " << device->getCurrentPresetName() << '\n';
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
