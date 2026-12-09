#ifndef OMNIPERCEPTION__DECIDER_HPP
#define OMNIPERCEPTION__DECIDER_HPP

#include <Eigen/Dense>
#include <cstdint>
#include <list>
#include <opencv2/core.hpp>
#include <string>
#include <unordered_map>
#include <vector>

#include "detection.hpp"
#include "io/command.hpp"
#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/target.hpp"

namespace omniperception
{
class Decider
{
public:
  explicit Decider(const std::string & config_path);

  io::Command decide(const std::vector<DetectionResult> & detection_queue);

  // 返回值单位是 degree。先解出装甲板在相机前的位置，再用 R、t 变到车体中心。
  // 坐标系与电控一致：x 朝后，y 朝右，z 朝上。yaw 为 0 表示目标在正后方。
  // 主相机装在小 yaw 上、朝前。发给大小 yaw 的世界角 = 当前大 yaw + 这个 yaw + 180°。
  Eigen::Vector2d delta_angle(
    const std::list<auto_aim::Armor> & armors, const std::string & camera);

  bool armor_filter(
    std::list<auto_aim::Armor> & armors, const std::vector<uint8_t> & ignore_ids);

  void set_priority(std::list<auto_aim::Armor> & armors);
  // 对队列中的每一个 DetectionResult 进行过滤，同时将 DetectionResult 排序。
  // ignore_ids 是导航发来的机器人编号。
  void sort(
    std::vector<DetectionResult> & detection_queue, const std::vector<uint8_t> & ignore_ids);

  Eigen::Vector4d get_target_info(
    const std::list<auto_aim::Armor> & armors, const std::list<auto_aim::Target> & targets);

  void get_auto_aim_target(
    std::list<auto_aim::Armor> & armors, const std::vector<int8_t> & auto_aim_target);

private:
  struct CameraGeometry
  {
    cv::Matx33d camera_matrix;
    cv::Mat distort_coeffs;
    Eigen::Matrix3d R_camera2body;
    Eigen::Vector3d t_camera2body;
  };

  int mode_;
  auto_aim::Color enemy_color_;
  std::unordered_map<std::string, CameraGeometry> cameras_;

  // 定义ArmorName到ArmorPriority的映射类型
  using PriorityMap = std::unordered_map<auto_aim::ArmorName, auto_aim::ArmorPriority>;

  const PriorityMap mode1 = {
    {auto_aim::ArmorName::THREE, auto_aim::ArmorPriority::FIRST},
    {auto_aim::ArmorName::FOUR, auto_aim::ArmorPriority::FIRST},
    {auto_aim::ArmorName::ONE, auto_aim::ArmorPriority::SECOND},
    {auto_aim::ArmorName::FIVE, auto_aim::ArmorPriority::THIRD},
    {auto_aim::ArmorName::SENTRY, auto_aim::ArmorPriority::THIRD},
    {auto_aim::ArmorName::TWO, auto_aim::ArmorPriority::FORTH},
    {auto_aim::ArmorName::OUTPOST, auto_aim::ArmorPriority::FIFTH},
    {auto_aim::ArmorName::BASE, auto_aim::ArmorPriority::FIFTH},
    {auto_aim::ArmorName::NOT_ARMOR, auto_aim::ArmorPriority::FIFTH}};

  const PriorityMap mode2 = {
    {auto_aim::ArmorName::TWO, auto_aim::ArmorPriority::FIRST},
    {auto_aim::ArmorName::ONE, auto_aim::ArmorPriority::SECOND},
    {auto_aim::ArmorName::THREE, auto_aim::ArmorPriority::SECOND},
    {auto_aim::ArmorName::FOUR, auto_aim::ArmorPriority::SECOND},
    {auto_aim::ArmorName::FIVE, auto_aim::ArmorPriority::SECOND},
    {auto_aim::ArmorName::SENTRY, auto_aim::ArmorPriority::THIRD},
    {auto_aim::ArmorName::OUTPOST, auto_aim::ArmorPriority::THIRD},
    {auto_aim::ArmorName::BASE, auto_aim::ArmorPriority::THIRD},
    {auto_aim::ArmorName::NOT_ARMOR, auto_aim::ArmorPriority::THIRD}};

  const PriorityMap mode3 = {
    {auto_aim::ArmorName::ONE, auto_aim::ArmorPriority::FIRST},
    {auto_aim::ArmorName::THREE, auto_aim::ArmorPriority::SECOND},
    {auto_aim::ArmorName::FOUR, auto_aim::ArmorPriority::SECOND},
    {auto_aim::ArmorName::SENTRY, auto_aim::ArmorPriority::FORTH},
    {auto_aim::ArmorName::TWO, auto_aim::ArmorPriority::FORTH},
    {auto_aim::ArmorName::FIVE, auto_aim::ArmorPriority::FIFTH},
    {auto_aim::ArmorName::OUTPOST, auto_aim::ArmorPriority::FIFTH},
    {auto_aim::ArmorName::BASE, auto_aim::ArmorPriority::FIFTH},
    {auto_aim::ArmorName::NOT_ARMOR, auto_aim::ArmorPriority::FIFTH}};
};

enum PriorityMode
{
  MODE_ONE = 1,
  MODE_TWO,
  MODE_THREE
};

}  // namespace omniperception

#endif
