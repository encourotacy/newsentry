#ifndef AUTO_AIM__TRACKER_HPP
#define AUTO_AIM__TRACKER_HPP

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "armor.hpp"
#include "solver.hpp"
#include "target.hpp"

namespace auto_aim {

class Tracker {
   public:
    Tracker(const std::string& config_path, Solver& solver);

    std::string state() const { return state_; };

    // ignore_ids 是导航发来的机器人编号。空列表表示都不忽略。
    void filter(std::list<Armor>& armors, cv::Point2f img_center,
                const std::vector<uint8_t>& ignore_ids = {});

    std::list<Target> track(std::list<Armor>& armors, std::chrono::steady_clock::time_point t);

   private:
    Solver& solver_;
    Color enemy_color_;

    std::chrono::steady_clock::time_point last_timestamp_;
    std::string state_;  // 当前跟踪状态
    int detect_count_;   // 观察到目标的帧数
    int lost_count_;     // 丢失目标的帧数
    Target target_;      // 目标

    void state_machine(bool found);
    bool set_target(std::list<Armor>& armors, std::chrono::steady_clock::time_point t);
    bool update_target(std::list<Armor>& armors, std::chrono::steady_clock::time_point t);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TRACKER_HPP