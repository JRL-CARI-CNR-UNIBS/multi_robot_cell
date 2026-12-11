"""Which robot cell a TAMP scene runs on, and the MoveIt configuration of that cell.

Shared by pipeline.launch.py, generate_trajectories.launch.py and generate_collisions.launch.py
(imported from this directory; not a launch file itself). The cell is a property of the SCENE:
its task YAML may carry a top-level ``cell:`` key -- absent means ``dual``, the two-robot cell
every scene before fabricator4 was written for -- so a scene cannot be run on a cell it was not
built for, and no launch argument has to be kept in step with it.

tamp_core knows no cell by name: each cell directory next to it carries a ``cell.yaml`` naming
its MoveIt files (see ``scripts/cell_registry.py``).
"""
import os
import sys
import xml.etree.ElementTree as ET

import yaml
from launch_ros.substitutions import FindPackageShare  # noqa: F401  (kept for importers)
from moveit_configs_utils import MoveItConfigsBuilder

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "scripts"))
from cell_registry import cell_of_task, get_cell, scene_path  # noqa: E402,F401


def robot_count(task_file):
    with open(task_file) as f:
        return len((yaml.safe_load(f) or {}).get("robots", {}))


def cell_files(cell, context=None):
    """(urdf xacro, srdf file, srdf_is_xacro, joint_limits, kinematics or None, ompl or None,
    moveit controllers) of ``cell``."""
    c = get_cell(cell)
    srdf = c.moveit("srdf")
    return (c.moveit("urdf"), srdf, srdf.endswith(".xacro"), c.moveit("joint_limits"),
            c.moveit("kinematics"), c.moveit("ompl"), c.moveit("controllers"))


def moveit_config_for(cell, context):
    """MoveItConfigs of ``cell`` for the offline MoveIt nodes (trajectory generator)."""
    urdf, srdf, _, limits, kin, ompl, controllers = cell_files(cell, context)
    mappings = get_cell(cell).mappings()
    b = (MoveItConfigsBuilder("manipulator", package_name=get_cell(cell).package)
         .robot_description(file_path=urdf, mappings=mappings)
         .robot_description_semantic(file_path=srdf, mappings=mappings))
    if kin:
        b = b.robot_description_kinematics(file_path=kin)
    cfg = (b.trajectory_execution(file_path=controllers)
           .planning_pipelines(default_planning_pipeline="ompl", pipelines=["ompl"])
           .joint_limits(file_path=limits)
           .to_moveit_configs())
    if ompl:
        # planning_pipelines() only reads config/<pipeline>_planning.yaml: swap in the cell's
        # file (same planner configs, one group entry per robot), as the bringup does.
        with open(ompl) as f:
            cfg.planning_pipelines["ompl"] = yaml.safe_load(f)
    validate_codegen_kinematics(cell, cfg.robot_description["robot_description"])
    return cfg


def validate_codegen_kinematics(cell, urdf_xml):
    """Fail before planning if a cell's baked VAMP frames differ from MoveIt.

    Opt-in for cells declaring vamp.kinematic_models; fixed gripper joints in
    the FK models represent q=0 and therefore retain the original joint origin.
    """
    c = get_cell(cell)
    models = (c.spec.get("vamp") or {}).get("kinematic_models", [])
    if not models:
        return
    current = {j.get("name"): j for j in ET.fromstring(urdf_xml).findall("joint")}

    def vector(joint, tag, attribute, default):
        element = joint.find(tag)
        return tuple(float(x) for x in (element.get(attribute, default) if element is not None else default).split())

    for model in models:
        for joint in ET.parse(c.path(model)).getroot().findall("joint"):
            live = current.get(joint.get("name"))
            same = live is not None
            if same:
                same = all(joint.find(tag).get("link") == live.find(tag).get("link")
                           for tag in ("parent", "child"))
                fields = [("origin", "xyz", "0 0 0"), ("origin", "rpy", "0 0 0")]
                if joint.get("type") != "fixed":
                    same = same and joint.get("type") == live.get("type")
                    fields += [("axis", "xyz", "1 0 0"), ("limit", "lower", "0"), ("limit", "upper", "0")]
                for tag, attribute, default in fields:
                    a, b = vector(joint, tag, attribute, default), vector(live, tag, attribute, default)
                    same = same and len(a) == len(b) and all(abs(x-y) < 1e-10 for x, y in zip(a, b))
            if not same:
                raise RuntimeError(f"cell '{cell}': stale VAMP kinematics at {joint.get('name')} "
                                   f"in {model}; regenerate the cell's VAMP modules before planning")


def description_and_semantic(cell, context):
    """(robot_description XML, robot_description_semantic text) of ``cell`` -- what the FCL
    collision node takes."""
    import xacro

    urdf, srdf, srdf_xacro, *_ = cell_files(cell, context)
    mappings = get_cell(cell).mappings()
    if srdf_xacro:
        semantic = xacro.process_file(srdf, mappings=mappings).toxml()
    else:
        with open(srdf) as f:
            semantic = f.read()
    return xacro.process_file(urdf, mappings=mappings).toxml(), semantic
