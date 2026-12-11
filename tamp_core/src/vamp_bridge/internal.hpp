// Shared by the bridge's translation units (all compiled with the same SIMD flags).
#pragma once

#include <vamp/collision/capt.hh>
#include <vamp/collision/environment.hh>
#include <vamp/vector.hh>

#include "multi_robot_cell_tamp/vamp_bridge.hpp"

namespace multi_robot_cell_tamp::vamp_bridge::detail
{

inline constexpr std::size_t kRake = vamp::FloatVectorWidth;
using EnvironmentVector = vamp::collision::Environment<vamp::FloatVector<kRake>>;

class CloudImpl final : public Cloud
{
public:
  CloudImpl(const std::vector<Point> & points, float point_radius, float r_min, float r_max)
  : capt(points, r_min, r_max, point_radius), n(points.size()) {}
  std::size_t size() const override {return n;}
  vamp::collision::CAPT capt;
  std::size_t n;
};

class PreparedSceneImpl final : public PreparedScene
{
public:
  explicit PreparedSceneImpl(const vamp::collision::Environment<float> & e) : env(e) {}
  EnvironmentVector env;
};

}  // namespace multi_robot_cell_tamp::vamp_bridge::detail
