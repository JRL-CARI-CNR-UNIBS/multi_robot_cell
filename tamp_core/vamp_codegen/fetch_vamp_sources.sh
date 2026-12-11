#!/usr/bin/env bash
# Fetch the VAMP sources the C++ side of tamp_core compiles against -- the free-space planner of
# trajectory_generator (`planning.free_space_planner: vamp`, src/vamp_bridge/) -- at pinned commits:
#
#   vamp_codegen/.vamp_src            KavrakiLab/vamp v0.6.4 (the release build_vamp.sh uses)
#   vamp_codegen/.vamp_deps/nigh      nearest-neighbour trees VAMP's RRT-Connect uses
#   vamp_codegen/.vamp_deps/pdqsort   the sort VAMP's point-cloud tree uses
#
# The two dependencies are the commits VAMP's own CMake fetches (cmake/Dependencies.cmake). All
# three are header-only here: nothing is built, and no Python environment is needed. Run it once,
# then rebuild the package from the workspace root (colcon build); CMake finds the sources and
# compiles the bridge. Without them the bridge is a stub and every leg is planned with OMPL.
#
#   ./vamp_codegen/fetch_vamp_sources.sh          # from tamp_core/
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${VAMP_SRC:-$HERE/.vamp_src}"
DEPS="${VAMP_DEPS:-$HERE/.vamp_deps}"

# name url ref(tag or "-") commit dir
fetch() {
  local name="$1" url="$2" ref="$3" commit="$4" dir="$5"
  if [ ! -d "$dir/.git" ]; then
    if [ "$ref" != "-" ]; then
      git clone --quiet --branch "$ref" --depth 1 "$url" "$dir"
    else
      git clone --quiet "$url" "$dir"
      git -C "$dir" checkout --quiet "$commit"
    fi
  fi
  local head
  head="$(git -C "$dir" rev-parse HEAD)"
  if [ "$head" != "$commit" ]; then
    echo "$dir is at $head, expected $commit ($name); remove it to re-clone"; exit 1
  fi
  echo "$name: $dir @ ${commit:0:7}"
}

mkdir -p "$DEPS"
fetch vamp    https://github.com/KavrakiLab/vamp.git v0.6.4 8fd768f9974a185a8aa2b4f370e595a8c3ca13cf "$SRC"
fetch nigh    https://github.com/kavrakilab/nigh.git -      97130999440647c204e0265d05a997dbd8da4e70 "$DEPS/nigh"
fetch pdqsort https://github.com/orlp/pdqsort.git    -      b1ef26a55cdb60d236a5cb199c4234c704f46726 "$DEPS/pdqsort"
echo "done: rebuild multi_robot_cell_tamp (colcon build, from the workspace root)"
