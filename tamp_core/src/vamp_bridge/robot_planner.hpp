// `Planner` for one compiled VAMP robot module. Included by each generated module_<name>.cpp
// AFTER that module's header, so every module lives in its own translation unit (module
// headers may define helpers at namespace scope and must not meet each other).
#pragma once

#include <chrono>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <vamp/planning/rrtc.hh>
#include <vamp/planning/simplify.hh>
#include <vamp/planning/validate.hh>
#include <vamp/random/halton.hh>

#include "internal.hpp"

namespace multi_robot_cell_tamp::vamp_bridge::detail
{

// Optional members of a module header (cricket's template has them; older headers may not).
template <typename T, typename = void>
struct HasJointNames : std::false_type {};
template <typename T>
struct HasJointNames<T, std::void_t<decltype(T::joint_names)>> : std::true_type {};

template <typename T, typename = void>
struct HasEndEffector : std::false_type {};
template <typename T>
struct HasEndEffector<T, std::void_t<decltype(T::end_effector)>> : std::true_type {};

template <typename T, typename = void>
struct HasEefk : std::false_type {};
template <typename T>
struct HasEefk<T, std::void_t<decltype(T::eefk(std::declval<const std::array<float, T::dimension> &>()))>>
  : std::true_type {};

template <typename Robot>
class RobotPlanner final : public Planner
{
  using Cfg = typename Robot::Configuration;
  static constexpr std::size_t kDim = Robot::dimension;

  static Cfg toCfg(const std::vector<double> & q)
  {
    typename Robot::ConfigurationArray a{};
    for (std::size_t i = 0; i < kDim && i < q.size(); ++i) {a[i] = static_cast<float>(q[i]);}
    return Cfg(a);
  }

  static std::vector<double> fromCfg(const Cfg & c)
  {
    const auto a = c.to_array();
    std::vector<double> q(kDim);
    for (std::size_t i = 0; i < kDim; ++i) {q[i] = static_cast<double>(a[i]);}
    return q;
  }

  static bool validCfg(const Cfg & c, const EnvironmentVector & env)
  {
    return vamp::planning::validate_motion<Robot, kRake, 1>(c, c, env);
  }

  static const EnvironmentVector & envOf(const PreparedScene & scene)
  {
    return static_cast<const PreparedSceneImpl &>(scene).env;
  }

public:
  std::string name() const override {return Robot::name;}

  std::vector<std::string> jointNames() const override
  {
    std::vector<std::string> out;
    if constexpr (HasJointNames<Robot>::value) {
      for (const auto & n : Robot::joint_names) {out.emplace_back(n);}
    }
    return out;
  }

  std::string endEffector() const override
  {
    if constexpr (HasEndEffector<Robot>::value) {return Robot::end_effector;}
    return {};
  }

  float minRadius() const override {return Robot::min_radius;}
  float maxRadius() const override {return Robot::max_radius;}
  bool hasEefk() const override {return HasEefk<Robot>::value;}

  std::array<float, 16> eefk(const std::vector<double> & q) const override
  {
    std::array<float, 16> out{};
    if constexpr (HasEefk<Robot>::value) {
      std::array<float, kDim> a{};
      for (std::size_t i = 0; i < kDim && i < q.size(); ++i) {a[i] = static_cast<float>(q[i]);}
      const Eigen::Matrix4f m = Robot::eefk(a).matrix();
      for (int k = 0; k < 16; ++k) {out[static_cast<std::size_t>(k)] = m.data()[k];}
    }
    return out;
  }

  std::vector<Sphere> spheres(const std::vector<double> & q) const override
  {
    typename Robot::template ConfigurationBlock<1> block;
    for (std::size_t i = 0; i < kDim; ++i) {block[i] = i < q.size() ? static_cast<float>(q[i]) : 0.0f;}
    typename Robot::template Spheres<1> out;
    Robot::template sphere_fk<1>(block, out);
    std::vector<Sphere> s(Robot::n_spheres);
    for (std::size_t i = 0; i < Robot::n_spheres; ++i) {
      s[i] = Sphere{out.x[{i, 0}], out.y[{i, 0}], out.z[{i, 0}], out.r[{i, 0}]};
    }
    return s;
  }

  bool inBounds(const std::vector<double> & q) const override
  {
    auto c = toCfg(q).trim();
    Robot::descale_configuration(c);
    return (c <= 1.0001F).all() && (c >= -0.0001F).all();
  }

  bool valid(const std::vector<double> & q, const PreparedScene & scene) const override
  {
    return validCfg(toCfg(q), envOf(scene));
  }

  Result plan(
    const std::vector<double> & start, const std::vector<double> & goal,
    const PreparedScene & scene, const Settings & settings) const override
  {
    using clock = std::chrono::steady_clock;
    Result r;
    const auto & env = envOf(scene);
    const Cfg s = toCfg(start);
    const Cfg g = toCfg(goal);
    const auto t0 = clock::now();
    if (!validCfg(s, env)) {
      r.why = "start in collision on the spheres";
      return r;
    }
    if (!validCfg(g, env)) {
      r.why = "goal in collision on the spheres";
      return r;
    }
    vamp::planning::RRTCSettings rs;
    rs.range = settings.range;
    rs.dynamic_domain = settings.dynamic_domain;
    rs.max_iterations = settings.max_iterations;
    rs.max_samples = settings.max_samples;
    auto rng = std::make_shared<vamp::rng::Halton<Robot>>();
    auto res = vamp::planning::RRTC<Robot, kRake, Robot::resolution>::solve(s, g, env, rs, rng);
    r.plan_s = std::chrono::duration<double>(clock::now() - t0).count();
    r.iterations = res.iterations;
    if (res.path.empty()) {
      r.why = "RRT-Connect found no path in " + std::to_string(res.iterations) + " iterations";
      if (!inBounds(start) || !inBounds(goal)) {
        r.why += " (start or goal outside the module's joint bounds)";
      }
      return r;
    }
    auto path = res.path;
    if (settings.simplify_iterations > 0 &&
      (settings.reduce || settings.shortcut || settings.bspline))
    {
      const auto t1 = clock::now();
      vamp::planning::SimplifySettings ss;
      ss.max_iterations = settings.simplify_iterations;
      ss.operations.clear();
      if (settings.reduce) {ss.operations.push_back(vamp::planning::REDUCE);}
      if (settings.shortcut) {ss.operations.push_back(vamp::planning::SHORTCUT);}
      if (settings.bspline) {ss.operations.push_back(vamp::planning::BSPLINE);}
      auto srng = std::make_shared<vamp::rng::Halton<Robot>>();
      auto simplified = vamp::planning::simplify<Robot, kRake, Robot::resolution>(path, env, ss, srng);
      if (simplified.path.size() >= 2) {path = simplified.path;}
      r.simplify_s = std::chrono::duration<double>(clock::now() - t1).count();
    }
    r.path.reserve(path.size());
    for (const auto & c : path) {r.path.push_back(fromCfg(c));}
    r.solved = true;
    return r;
  }
};

}  // namespace multi_robot_cell_tamp::vamp_bridge::detail
