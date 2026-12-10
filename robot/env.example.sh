# Site settings of the robot experiments. Copy, fill in, and source before a recipe of robot/recipes.

# Checkout of https://github.com/amazon-far/fpo-control at commit 8f460e4415a2a6debfbeb689093f5e36140bd178.
#   manipulation:  set up with manipulation_experiments/setup_env.sh, base policies in manipulation_experiments/downloaded_checkpoints,
#                  then: pip install -e <this repository> and python robot/manipulation/apply_flowrdm.py $FPO_CONTROL/manipulation_experiments
#   Isaac Lab:     set up with isaaclab_experiments/setup_env.sh (Isaac Sim 4.5.0 and the pinned Isaac Lab)
export FPO_CONTROL=/path/to/fpo-control

# Motion tracking: checkout of https://github.com/HybridRobotics/whole_body_tracking at commit cd65172 (the submodule of
# fpo-control), and the folder with the retargeted LAFAN1 motions as <motion>.npz.
export WHOLE_BODY_TRACKING=/path/to/whole_body_tracking
export MOTIONS=/path/to/motions

# Output directory of the runs.
export RUNS=/path/to/runs

# Offscreen rendering of the manipulation environments.
export MUJOCO_GL=egl
