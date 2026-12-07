#include <libobsensor/ObSensor.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int width = 1280;
constexpr int height = 800;
constexpr size_t frameBytes = width * height * 2;
constexpr int defaultDepthCount = 60;
constexpr int colorCount = 4;
constexpr int discardCount = 24;

struct Capture {
    // 一路视频流对应一个缓冲区。回调写入帧负载，主线程轮询计数和错误标志。
    std::vector<uint8_t> data;
    std::atomic<int> count{0};
    std::atomic<bool> invalid{false};
    const int requested;
    const int stride;
    int seen = 0;
    float scale = 0;

    Capture(int frames, int frameStride) : data(frameBytes * frames), requested(frames), stride(frameStride) {}

    void add(const std::shared_ptr<ob::Frame> &frame, bool depth) {
        // 跳过预热帧，按 stride 抽样。深度逐帧保存，彩色只保留少量样张。
        if (++seen <= discardCount || (seen - discardCount - 1) % stride || count >= requested) {
            return;
        }
        if (!frame || frame->getDataSize() != frameBytes ||
            frame->getFormat() != (depth ? OB_FORMAT_Y16 : OB_FORMAT_YUYV)) {
            invalid = true;
            return;
        }
        if (depth) {
            float frameScale = frame->as<ob::DepthFrame>()->getValueScale();
            if (!std::isfinite(frameScale) || frameScale <= 0 || (scale > 0 && scale != frameScale)) {
                invalid = true;
                return;
            }
            scale = frameScale;
        }
        std::copy_n(frame->getData(), frameBytes, data.begin() + count.load() * frameBytes);
        ++count;  // 先完成拷贝再让主线程看到新增帧。
    }

    void save(const std::string &path) const {
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.write(reinterpret_cast<const char *>(data.data()), data.size());
        file.close();
    }
};

void printProfile(std::ostream &out, const ob::VideoStreamProfile &profile) {
    const auto intr = profile.getIntrinsic();
    const auto dist = profile.getDistortion();
    // 按 OpenCV 有理畸变的参数顺序写入元数据。
    out << "{\"fx\":" << intr.fx << ",\"fy\":" << intr.fy << ",\"cx\":" << intr.cx << ",\"cy\":" << intr.cy
        << ",\"distortion_model\":" << dist.model << ",\"distortion\":["
        << dist.k1 << ',' << dist.k2 << ',' << dist.p1 << ',' << dist.p2 << ','
        << dist.k3 << ',' << dist.k4 << ',' << dist.k5 << ',' << dist.k6 << "]}";
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: capture_rgbd OUTPUT_DIR [DEPTH_FRAME_COUNT]\n";
        return 2;
    }
    try {
        int depthCount = defaultDepthCount;
        if (argc == 3) {
            size_t parsed = 0;
            const std::string count = argv[2];
            depthCount = std::stoi(count, &parsed);
            if (parsed != count.size() || depthCount < 1 || depthCount > 300) {
                throw std::invalid_argument("Depth frame count must be between 1 and 300");
            }
        }
        ob::Context::setLoggerSeverity(OB_LOG_SEVERITY_ERROR);
        ob::Context context;
        context.enableNetDeviceEnumeration(false);
        const auto list = context.queryDeviceList();
        int selected = -1;
        for (uint32_t index = 0; index < list->getCount(); ++index) {
            if (list->getVid(index) == 0x2bc5 && list->getPid(index) == 0x0840) {
                if (selected >= 0) throw std::runtime_error("Connect one Gemini 305");
                selected = index;
            }
        }
        if (selected < 0) throw std::runtime_error("Gemini 305 not connected");
        const auto device = list->getDevice(selected);
        const auto info = device->getDeviceInfo();
        const std::string mode = device->getCurrentDepthWorkMode().name;
        Capture colorFrames(colorCount, depthCount > defaultDepthCount ? (depthCount - 1) / (colorCount - 1) : 17);
        Capture depthFrames(depthCount, 1);
        auto color = device->getSensor(OB_SENSOR_COLOR);
        auto depth = device->getSensor(OB_SENSOR_DEPTH);
        auto colorProfile = color->getStreamProfileList()->getVideoStreamProfile(width, height, OB_FORMAT_YUYV, 30);
        auto depthProfile = depth->getStreamProfileList()->getVideoStreamProfile(width, height, OB_FORMAT_Y16, 30);
        // 两路回调独立采样。外参是原生彩色坐标到原生深度坐标，平移单位为毫米。
        const auto c2d = colorProfile->getExtrinsicTo(depthProfile);

        color->start(colorProfile, [&](const auto &frame) { colorFrames.add(frame, false); });
        try {
            depth->start(depthProfile, [&](const auto &frame) { depthFrames.add(frame, true); });
        } catch (...) {
            color->stop();
            throw;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(
            depthCount > defaultDepthCount ? 20 : 10
        );
        while ((colorFrames.count < colorCount || depthFrames.count < depthCount) &&
               !colorFrames.invalid && !depthFrames.invalid && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        depth->stop();
        color->stop();
        if (colorFrames.count != colorCount || depthFrames.count != depthCount ||
            colorFrames.invalid || depthFrames.invalid) {
            throw std::runtime_error("Invalid or incomplete RGB/depth capture");
        }

        const std::string directory = argv[1];
        colorFrames.save(directory + "/color.yuyv");
        depthFrames.save(directory + "/depth.y16");
        std::ofstream meta(directory + "/camera.json");
        meta.exceptions(std::ios::failbit | std::ios::badbit);
        meta << std::setprecision(9) << "{\"serial\":" << std::quoted(info->getSerialNumber())
             << ",\"firmware\":" << std::quoted(info->getFirmwareVersion()) << ",\"work_mode\":" << std::quoted(mode)
             << ",\"width\":" << width << ",\"height\":" << height << ",\"fps\":30,\"color_count\":" << colorCount
             << ",\"depth_count\":" << depthCount << ",\"scale_mm\":" << depthFrames.scale << ",\"color\":";
        printProfile(meta, *colorProfile);
        meta << ",\"depth\":";
        printProfile(meta, *depthProfile);
        meta << ",\"color_to_depth_rotation\":[";
        for (int i = 0; i < 9; ++i) meta << (i ? "," : "") << c2d.rot[i];
        meta << "],\"color_to_depth_translation_mm\":[" << c2d.trans[0] << ',' << c2d.trans[1] << ',' << c2d.trans[2] << "]}\n";
        meta.close();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
