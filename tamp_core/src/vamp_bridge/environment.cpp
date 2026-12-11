// Scene -> VAMP environment, and point clouds -> CAPT. Robot-independent.
#include <Eigen/Geometry>

#include <vamp/collision/factory.hh>

#include "internal.hpp"

namespace multi_robot_cell_tamp::vamp_bridge
{

bool compiled() {return true;}

std::shared_ptr<const Cloud> makeCloud(
  const std::vector<Point> & points, float point_radius, float r_min, float r_max)
{
  if (points.empty()) {return nullptr;}
  return std::make_shared<detail::CloudImpl>(points, point_radius, r_min, r_max);
}

std::shared_ptr<const PreparedScene> prepare(const Scene & scene)
{
  namespace vc = vamp::collision;
  vc::Environment<float> e;
  for (const auto & s : scene.spheres) {
    e.spheres.emplace_back(vc::factory::sphere::flat(s.x, s.y, s.z, s.r));
  }
  for (const auto & b : scene.boxes) {
    e.cuboids.emplace_back(
      b.centre[0], b.centre[1], b.centre[2],
      b.axes[0][0], b.axes[0][1], b.axes[0][2],
      b.axes[1][0], b.axes[1][1], b.axes[1][2],
      b.axes[2][0], b.axes[2][1], b.axes[2][2],
      b.half[0], b.half[1], b.half[2]);
  }
  for (const auto & c : scene.cylinders) {
    e.cylinders.emplace_back(
      vc::factory::cylinder::endpoints::flat(c.a[0], c.a[1], c.a[2], c.b[0], c.b[1], c.b[2], c.r));
  }
  for (const auto & cloud : scene.clouds) {
    if (cloud) {e.pointclouds.push_back(static_cast<const detail::CloudImpl &>(*cloud).capt);}
  }
  if (!scene.attached.empty()) {
    // The spheres are already in the end-effector frame: the attachment's own offset is the
    // identity, and `fkcc_attach` poses it at the end-effector link at every check.
    vc::Attachment<float> a(Eigen::Isometry3f::Identity());
    for (const auto & s : scene.attached) {a.spheres.emplace_back(s.x, s.y, s.z, s.r);}
    e.attachments.emplace(a);
  }
  e.sort();
  return std::make_shared<detail::PreparedSceneImpl>(e);
}

}  // namespace multi_robot_cell_tamp::vamp_bridge
