#ifndef IO__ROS2_SUBSCRIBE_HPP
#define IO__ROS2_SUBSCRIBE_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace io {
enum class ROS2Mode : int { auto_aim = 0, outpost = 1 };

class ArmorIgnoreSubscriber {
   public:
    ArmorIgnoreSubscriber(const std::string& config_path);
    ~ArmorIgnoreSubscriber();

    // 导航发来的机器人编号。1 英雄，2 工程，3/4 步兵，6 哨兵，7 前哨站，8 基地。
    std::vector<uint8_t> ignore_ids() const;

   private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

class StateSubscriber {
   public:
    explicit StateSubscriber(const std::string& config_path);
    ~StateSubscriber();
    
    ROS2Mode mode() const;

    std::string mode_name() const;

   private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace io

#endif  // IO__ROS2_SUBSCRIBE_HPP