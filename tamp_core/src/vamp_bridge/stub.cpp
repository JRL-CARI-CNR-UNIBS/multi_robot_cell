// The bridge without VAMP (no source at configure time): no module, no cloud, no scene.
// `planning.free_space_planner: vamp` then falls back to OMPL for every leg, with a warning.
#include "multi_robot_cell_tamp/vamp_bridge.hpp"

namespace multi_robot_cell_tamp::vamp_bridge
{
bool compiled() {return false;}
std::vector<std::string> availableModules() {return {};}
std::unique_ptr<Planner> makePlanner(const std::string &) {return nullptr;}
std::shared_ptr<const Cloud> makeCloud(const std::vector<Point> &, float, float, float) {return nullptr;}
std::shared_ptr<const PreparedScene> prepare(const Scene &) {return nullptr;}
}  // namespace multi_robot_cell_tamp::vamp_bridge
