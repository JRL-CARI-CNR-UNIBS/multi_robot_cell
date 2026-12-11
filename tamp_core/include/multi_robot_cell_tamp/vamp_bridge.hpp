// VAMP free-space planning for the trajectory generator (`planning.free_space_planner: vamp`).
//
// This header is the whole boundary between the MoveIt node and VAMP. Nothing of VAMP and
// nothing of Eigen crosses it: the bridge library is compiled on its own, with the SIMD flags
// VAMP needs (-march=native) and hidden symbols, so the vectorised Eigen and VAMP code it
// instantiates can never be mixed with the node's own, compiled without them. Everything here
// is plain data in the WORLD frame of the MoveIt model.
//
// One `Planner` per compiled VAMP robot module (`<cell>/vamp_modules/**/<module>.hh`). Which
// module plans which MoveIt group is decided by the caller (joint names and an end-effector
// check against MoveIt; see trajectory_generator.cpp, `vampFor`).
//
// When the package is built without VAMP (no source under vamp_codegen/.vamp_src, see
// vamp_codegen/fetch_vamp_sources.sh), `compiled()` is false and `availableModules()` is
// empty: the generator then plans every leg with OMPL, as before.
#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#define TAMP_VAMP_API __attribute__((visibility("default")))

namespace multi_robot_cell_tamp::vamp_bridge
{

using Point = std::array<float, 3>;

struct Sphere
{
  float x, y, z, r;
};

/// An oriented box: centre, its three unit axes (the columns of its rotation) and the half
/// extent along each.
struct Box
{
  Point centre;
  std::array<Point, 3> axes;
  Point half;
};

/// A solid cylinder between the centres of its two caps.
struct Cylinder
{
  Point a, b;
  float r;
};

/// A point cloud, built once into VAMP's CAPT tree and shared between scenes.
class TAMP_VAMP_API Cloud
{
public:
  virtual ~Cloud() = default;
  virtual std::size_t size() const = 0;
};

/// Build a cloud. `point_radius` is the radius every point is inflated by; `r_min` / `r_max`
/// bound the radii of the spheres it will be queried with (the module's sphere radii).
/// nullptr for an empty cloud, or when VAMP is not compiled in.
TAMP_VAMP_API std::shared_ptr<const Cloud> makeCloud(
  const std::vector<Point> & points, float point_radius, float r_min, float r_max);

/// The world one leg is planned in.
struct Scene
{
  std::vector<Sphere> spheres;
  std::vector<Box> boxes;
  std::vector<Cylinder> cylinders;
  std::vector<std::shared_ptr<const Cloud>> clouds;
  /// The carried object, as spheres in the frame of the module's end-effector link
  /// (`Planner::endEffector`). Empty: nothing carried.
  std::vector<Sphere> attached;
};

/// A scene converted once into VAMP's vectorised environment, reused by every query of a leg.
class TAMP_VAMP_API PreparedScene
{
public:
  virtual ~PreparedScene() = default;
};

TAMP_VAMP_API std::shared_ptr<const PreparedScene> prepare(const Scene & scene);

struct Settings
{
  // RRT-Connect (vamp::planning::RRTCSettings)
  float range{2.0f};
  bool dynamic_domain{true};
  std::size_t max_iterations{100000};
  std::size_t max_samples{100000};
  // simplification (vamp::planning::SimplifySettings): `simplify_iterations` rounds of the
  // listed operations; 0 keeps RRT-Connect's path as it is
  std::size_t simplify_iterations{5};
  bool reduce{true};
  bool shortcut{true};
  bool bspline{true};
};

struct Result
{
  bool solved{false};
  std::string why;                          ///< the reason, when not solved
  std::vector<std::vector<double>> path;    ///< waypoints, in the module's joint order
  double plan_s{0.0};
  double simplify_s{0.0};
  std::size_t iterations{0};
};

class TAMP_VAMP_API Planner
{
public:
  virtual ~Planner() = default;
  virtual std::string name() const = 0;
  /// The module's joints, in its configuration order. Empty: the module does not name them
  /// (it cannot be matched to a MoveIt group).
  virtual std::vector<std::string> jointNames() const = 0;
  /// The link the carried object is attached at (`fkcc_attach`) and `eefk` returns. Empty:
  /// the module does not name it.
  virtual std::string endEffector() const = 0;
  virtual float minRadius() const = 0;
  virtual float maxRadius() const = 0;
  virtual bool hasEefk() const = 0;
  /// The end-effector pose, a column-major 4x4 in the module's frame.
  virtual std::array<float, 16> eefk(const std::vector<double> & q) const = 0;
  /// The module's collision spheres at `q`.
  virtual std::vector<Sphere> spheres(const std::vector<double> & q) const = 0;
  /// Within the module's joint bounds.
  virtual bool inBounds(const std::vector<double> & q) const = 0;
  /// Collision-free in `scene` (robot vs. environment, carried object vs. environment).
  virtual bool valid(const std::vector<double> & q, const PreparedScene & scene) const = 0;
  /// RRT-Connect (Halton sampler: the same query gives the same path), then simplification.
  /// The path starts at `start` and ends at `goal`, to float precision.
  virtual Result plan(
    const std::vector<double> & start, const std::vector<double> & goal,
    const PreparedScene & scene, const Settings & settings) const = 0;
};

/// Whether the bridge was built with VAMP.
TAMP_VAMP_API bool compiled();
/// The robot modules compiled in.
TAMP_VAMP_API std::vector<std::string> availableModules();
/// nullptr for a module that was not compiled in.
TAMP_VAMP_API std::unique_ptr<Planner> makePlanner(const std::string & module);

}  // namespace multi_robot_cell_tamp::vamp_bridge
