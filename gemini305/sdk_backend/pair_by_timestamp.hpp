#pragma once

#include <libobsensor/ObSensor.hpp>

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <utility>

// 切换预设后，SDK 可能把相邻曝光的帧放到同一个 FrameSet。保留少量历史帧，按设备时钟配对。
class PairByTimestamp {
public:
    struct Pair {
        std::shared_ptr<ob::Frame> first;
        std::shared_ptr<ob::Frame> second;
        uint64_t deltaUs;
    };

    std::optional<Pair> push(const std::shared_ptr<ob::Frame> &first, const std::shared_ptr<ob::Frame> &second) {
        append(first_, first, lastFirst_);
        append(second_, second, lastSecond_);
        while (!first_.empty() && !second_.empty()) {
            const auto firstUs = first_.front().timestampUs;
            const auto secondUs = second_.front().timestampUs;
            const bool firstIsOlder = firstUs < secondUs;
            const auto deltaUs = firstIsOlder ? secondUs - firstUs : firstUs - secondUs;
            if (deltaUs <= 5000) {
                Pair pair{std::move(first_.front().frame), std::move(second_.front().frame), deltaUs};
                first_.pop_front();
                second_.pop_front();
                return pair;
            }
            (firstIsOlder ? first_ : second_).pop_front();
        }
        return std::nullopt;
    }

private:
    struct PendingFrame {
        std::shared_ptr<ob::Frame> frame;
        uint64_t timestampUs;
    };

    static void append(std::deque<PendingFrame> &pending, const std::shared_ptr<ob::Frame> &frame, uint64_t &last) {
        if (!frame) {
            return;
        }
        const auto timestamp = frame->getTimeStampUs();
        if (timestamp <= last) {
            return;
        }
        last = timestamp;
        pending.push_back({frame, timestamp});
        if (pending.size() > 4) {
            pending.pop_front();
        }
    }

    std::deque<PendingFrame> first_, second_;
    uint64_t lastFirst_ = 0;
    uint64_t lastSecond_ = 0;
};
