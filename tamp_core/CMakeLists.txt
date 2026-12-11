cmake_minimum_required(VERSION 3.8)
project(multi_robot_cell_tamp)

# Optimised by default. A plain `colcon build` passes no build type, which compiled this
# package at -O0: the generator's own Eigen math, resampling and per-sample loops ran several
# times slower (sample validation 1.9x on int_cluttered_np, 2026-10-06) for identical output.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (default Release)" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_ros_planning REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(geometric_shapes REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(yaml-cpp REQUIRED)

# --- resample: pure C++, no ROS -------------------------------------------- #
# Deliberately free of ROS and MoveIt so the uniform-Δt logic can be unit-tested
# without a robot, a scene, or a running node. It is the piece the whole offset
# identity depends on, so it must be testable in isolation.
add_library(resample SHARED src/resample.cpp)
target_include_directories(resample PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(resample PUBLIC cxx_std_17)

install(TARGETS resample
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

# --- tamp_vamp_bridge: VAMP free-space planning for trajectory_generator ------ #
# `planning.free_space_planner: vamp` (or `planner:=vamp` on the launch files). A shared library
# of its own: VAMP needs SIMD flags (-march=native) the rest of the package is not built with,
# and its symbols are hidden, so its vectorised Eigen/VAMP code never meets the node's. Its
# interface (include/multi_robot_cell_tamp/vamp_bridge.hpp) carries plain data only.
#
# One translation unit per robot module found in the cells (<cell>/vamp_modules/[<m>/]<m>.hh,
# plus the sibling iiwa_ur_cell's, as vamp_codegen/build_vamp.sh registers them). Without the
# VAMP sources (vamp_codegen/fetch_vamp_sources.sh) the bridge is a stub with no module, and the
# generator plans every leg with OMPL.
option(TAMP_WITH_VAMP "Build the VAMP free-space planner when its sources are present" ON)
set(TAMP_VAMP_SRC "${CMAKE_CURRENT_SOURCE_DIR}/vamp_codegen/.vamp_src" CACHE PATH
  "VAMP source tree (vamp_codegen/fetch_vamp_sources.sh)")
set(TAMP_VAMP_DEPS "${CMAKE_CURRENT_SOURCE_DIR}/vamp_codegen/.vamp_deps" CACHE PATH
  "VAMP's header-only dependencies, nigh and pdqsort (vamp_codegen/fetch_vamp_sources.sh)")
set(TAMP_VAMP_ARCH "-march=native" CACHE STRING
  "SIMD flags of the VAMP bridge (AVX2 or NEON is required by VAMP)")
set(TAMP_VAMP_MODULES "" CACHE STRING
  "Robot modules to compile, by header stem (;-separated). Empty: every module found")

set(_vamp_ok FALSE)
if(TAMP_WITH_VAMP)
  if(EXISTS "${TAMP_VAMP_SRC}/src/impl/vamp/vector.hh" AND
     EXISTS "${TAMP_VAMP_DEPS}/nigh/src/nigh/kdtree_batch.hpp" AND
     EXISTS "${TAMP_VAMP_DEPS}/pdqsort/pdqsort.h")
    set(_vamp_ok TRUE)
  else()
    message(WARNING "VAMP sources not found (${TAMP_VAMP_SRC}, ${TAMP_VAMP_DEPS}): the VAMP "
      "free-space planner is disabled and every leg is planned with OMPL. Run "
      "tamp_core/vamp_codegen/fetch_vamp_sources.sh and rebuild to enable it.")
  endif()
endif()

if(_vamp_ok)
  find_package(Eigen3 REQUIRED NO_MODULE)
  get_filename_component(_repo "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
  file(GLOB _vamp_headers
    "${_repo}/*/vamp_modules/*.hh"
    "${_repo}/*/vamp_modules/*/*.hh"
    "${_repo}/../iiwa_ur_cell/vamp_modules/*.hh")
  set(_vamp_sources src/vamp_bridge/environment.cpp)
  set(_vamp_decls "")
  set(_vamp_entries "")
  set(_vamp_names "")
  foreach(_h IN LISTS _vamp_headers)
    if(_h MATCHES "/templates/" OR _h MATCHES "/inputs/")
      continue()
    endif()
    get_filename_component(_name "${_h}" NAME_WE)
    if(TAMP_VAMP_MODULES AND NOT _name IN_LIST TAMP_VAMP_MODULES)
      continue()
    endif()
    file(STRINGS "${_h}" _struct REGEX "struct ${_name}( |$)")
    if(NOT _struct)
      message(STATUS "VAMP bridge: ${_h} has no 'struct ${_name}', skipped")
      continue()
    endif()
    if(_name IN_LIST _vamp_names)
      message(STATUS "VAMP bridge: ${_h}: module ${_name} already registered, skipped")
      continue()
    endif()
    list(APPEND _vamp_names "${_name}")
    get_filename_component(_hreal "${_h}" REALPATH)
    set(TAMP_VAMP_MODULE "${_name}")
    set(TAMP_VAMP_HEADER "${_hreal}")
    set(_tu "${CMAKE_CURRENT_BINARY_DIR}/vamp_bridge/module_${_name}.cpp")
    configure_file(src/vamp_bridge/module.cpp.in "${_tu}" @ONLY)
    # Generated module headers are not ours to warn about.
    set_source_files_properties("${_tu}" PROPERTIES COMPILE_OPTIONS "-w")
    list(APPEND _vamp_sources "${_tu}")
    string(APPEND _vamp_decls "std::unique_ptr<Planner> make_${_name}();\n")
    string(APPEND _vamp_entries "    {\"${_name}\", &make_${_name}},\n")
    message(STATUS "VAMP bridge: module ${_name} (${_hreal})")
  endforeach()
  set(TAMP_VAMP_DECLS "${_vamp_decls}")
  set(TAMP_VAMP_ENTRIES "${_vamp_entries}")
  configure_file(src/vamp_bridge/registry.cpp.in
    "${CMAKE_CURRENT_BINARY_DIR}/vamp_bridge/registry.cpp" @ONLY)
  list(APPEND _vamp_sources "${CMAKE_CURRENT_BINARY_DIR}/vamp_bridge/registry.cpp")

  add_library(tamp_vamp_bridge SHARED ${_vamp_sources})
  separate_arguments(_vamp_arch UNIX_COMMAND "${TAMP_VAMP_ARCH}")
  target_compile_options(tamp_vamp_bridge PRIVATE ${_vamp_arch} -O3
    -fvisibility=hidden -fvisibility-inlines-hidden
    -Wno-pedantic -Wno-ignored-attributes -Wno-unused-parameter -Wno-sign-compare)
  target_compile_features(tamp_vamp_bridge PUBLIC cxx_std_17)
  target_include_directories(tamp_vamp_bridge
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src/vamp_bridge)
  target_include_directories(tamp_vamp_bridge SYSTEM PRIVATE
    "${TAMP_VAMP_SRC}/src/impl"
    "${TAMP_VAMP_DEPS}/nigh/src"
    "${TAMP_VAMP_DEPS}/pdqsort")
  target_link_libraries(tamp_vamp_bridge PRIVATE Eigen3::Eigen)
  list(LENGTH _vamp_names _n)
  message(STATUS "VAMP bridge: ${_n} robot module(s), flags ${TAMP_VAMP_ARCH}")
else()
  add_library(tamp_vamp_bridge SHARED src/vamp_bridge/stub.cpp)
  target_compile_features(tamp_vamp_bridge PUBLIC cxx_std_17)
  target_include_directories(tamp_vamp_bridge PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
endif()
install(TARGETS tamp_vamp_bridge
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)

# --- trajectory_generator: the offline motion stage ------------------------- #
add_executable(trajectory_generator src/trajectory_generator.cpp)
target_link_libraries(trajectory_generator resample yaml-cpp tamp_vamp_bridge)
ament_target_dependencies(trajectory_generator
  rclcpp moveit_core moveit_ros_planning moveit_msgs
  geometry_msgs shape_msgs geometric_shapes ament_index_cpp
  tf2 tf2_geometry_msgs tf2_eigen)
install(TARGETS trajectory_generator DESTINATION lib/${PROJECT_NAME})

# --- collision_generator: inter-robot mu -> forbidden offsets ---------------- #
add_executable(collision_generator src/collision_generator.cpp)
target_link_libraries(collision_generator resample yaml-cpp)
ament_target_dependencies(collision_generator
  rclcpp moveit_core moveit_ros_planning moveit_msgs shape_msgs geometry_msgs)
install(TARGETS collision_generator DESTINATION lib/${PROJECT_NAME})

# --- plan_oracle_check: independent replay of a final plan on real geometry --- #
# Driven by scripts/plan_oracle.py (ADR-0007 addendum 2026-09-21). Reads no mu, no
# spheres, no seam: only the URDF/SRDF, the scene's shapes and a tick-by-tick replay.
add_executable(plan_oracle_check src/plan_oracle.cpp)
ament_target_dependencies(plan_oracle_check
  rclcpp moveit_core geometric_shapes)
install(TARGETS plan_oracle_check DESTINATION lib/${PROJECT_NAME})

# --- schedule_executor: replay a solved schedule on the live controllers ----- #
# Python (rclpy): reads only JSON, so it needs no OR-Tools -- the solve happened
# in the thesis venv. Installed as an executable so `ros2 run`/launch find it.
# scene_visualizer.py, gripper_commander.py and process_commander.py are sibling
# modules the executors import at runtime; all land in the SAME lib/<pkg> dir so the
# executor's `sys.path.insert(dirname(...))` finds them when run as an installed node.
install(PROGRAMS
  scripts/schedule_executor.py
  scripts/cell_registry.py
  scripts/cell_hardware.py
  scripts/trajectory_gripper_commander.py
  scripts/teach_poses.py
  scripts/grip_gate.py
  scripts/tpg_executor.py
  scripts/tpg.py
  scripts/scene_visualizer.py
  scripts/show_scene.py
  scripts/gripper_commander.py
  scripts/process_commander.py
  scripts/vamp_sphere_overlay.py
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_resample test/test_resample.cpp)
  target_link_libraries(test_resample resample)
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(moveit_core moveit_ros_planning)
ament_package()
