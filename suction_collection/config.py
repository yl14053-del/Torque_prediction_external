"""SI units throughout. Servo limits are simulation assumptions, not EVT ratings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DT = 0.001
SAMPLE_HZ = 200
FLANGE_AREA = 0.115
DENSITY_MAX = 1000.0
MASS_MIN, MASS_MAX = 0.5, 15.0
FRONT_MASS_MAX = 7.5
FRONT_DENSITY_MAX = 800.0  # 0.8 g/cm^3; front-grasp boxes only
AREA_SCALE = (0.5, 1.5)
ASPECT = (1.0, 2.0)
HEIGHT = (0.05, 0.30)
ARM_JOINTS = tuple(f"elfin_joint{i}" for i in range(1, 7))
BASE_JOINTS = ("base_x_joint", "base_y_joint", "base_theta_joint")
START_SEED = (0.0, 0.7, 1.7, 0.0, -0.74159265, 0.0)
# URDF effort/velocity are zero. Explicit conservative simulation parameters:
TAU_MAX = (500., 900., 650., 180., 150., 120.)
QD_MAX = (1.5, 1.5, 1.5, 2., 2., 2.)
QDD_MAX = (4., 4., 4., 6., 6., 6.)
JERK_MAX = (40., 40., 40., 80., 80., 80.)
COMMAND_HZ = 100
DELAY_S = (.150, .350)
VISCOUS_RANGE = ((60., 100.),)*3 + ((20., 50.),)*3
COULOMB_RANGE = ((10., 50.),)*3 + ((2., 10.),)*3
SERVO_BANDWIDTH = (20., 60.)
SERVO_DAMPING_RATIO = (.6, 1.2)
SERVO_INTEGRAL_RATIO = (.1, .2)
INTEGRAL_LIMIT_FRAC = .05
GAIN_DESIGN_POSES = 256
GAIN_DESIGN_SEED = 0
GAIN_DESIGN_MARGIN = .08726646259971647
BASE_KP = (20000., 20000., 12000.)
BASE_KD = (4500., 4500., 2500.)
BASE_FORCE_MAX = (6000., 6000., 4000.)
PAD_RADIUS = 0.012
# Native URDF cup placement + frontmost z of the unscaled suction_cup_Link.STL.
# Place the hidden contact spheres' front plane on the original mesh's cup lip.
CUP_LINK_Z = .0604999998886844
CUP_CONTACT_Z = .053285352885723114
PAD_OFFSET = CUP_LINK_Z + CUP_CONTACT_Z - PAD_RADIUS
CUP_VISUAL_IS_ARRAY = False
FLANGE_SIZE_XY = (.250, .460)
CUP_ARRAY_COLS, CUP_ARRAY_ROWS = 5, 10
CUP_OUTER_RADIUS = .0213
CUP_EDGE_MARGIN = .010
CUP_GRID_X = tuple((i/(CUP_ARRAY_COLS-1)-.5)*(FLANGE_SIZE_XY[0]-2*(CUP_OUTER_RADIUS+CUP_EDGE_MARGIN))
                   for i in range(CUP_ARRAY_COLS))
CUP_GRID_Y = tuple((i/(CUP_ARRAY_ROWS-1)-.5)*(FLANGE_SIZE_XY[1]-2*(CUP_OUTER_RADIUS+CUP_EDGE_MARGIN))
                   for i in range(CUP_ARRAY_ROWS))
PAD_POINTS = tuple((x, y) for x in CUP_GRID_X for y in CUP_GRID_Y)
PAD_STIFFNESS = 4500.
PAD_DAMPING = 45.
FRONT_PAD_DAMPING = 300.  # damp the box + pad normal mode during side suction
PAD_TRAVEL = (-.025, .045)
PAD_GAP = .001
SEAL_TILT_MAX = .4363323129985824  # rad (25 degrees)
SUCTION_FORCE_DEFAULT = 450.0  # total gripper attraction, N; fixed demo
SUCTION_FORCE_RANGE = (400.0, 500.0)  # both grasp modes; normal / pre-release sampling, N
MIXED_OUTCOMES = ("normal", "forced_drop")
MIXED_OUTCOME_PROBABILITIES = (.9, .1)
SUPPORT_Z = .55
SUPPORT_THICKNESS = .035
SOURCE_BOTTOM_RANGE = {"top": (0., 1.35), "front": (1.35, 1.85)}
TARGET_HEIGHT_RANGE = (.05, .70)
CONTEXT_SECONDS = 28.
CONTEXT_SPEEDS = (.8, 1., 1.3)
CONTEXT_SETTLE_S = 1.
MAX_ROBOTS_PER_SCENE = 8
PLANNING_CLEARANCE = .01  # metres, checked on a private planning model only
SELF_COLLISION_CLEARANCE = .03  # extra room for high-friction wrist tracking errors
SUPPORT_PENETRATION_TOL = .005  # permits intended initial/release support contact
RUNTIME_SELF_PENETRATION_TOL = .000001
CARRY_HOLD_S = .5
PLACE_HOLD_S = .3
PLACE_TILT_MAX_DEG = 5.
SLIP_TRANSLATION_M = .02
SLIP_ROTATION_DEG = 5.
PHASES = {-1: "settle", 0: "context", 1: "approach", 2: "descend", 3: "press",
          4: "attach", 5: "lift", 6: "carry", 7: "lower", 8: "release", 9: "retreat", 10: "tail"}


def settings():
    return {k: v for k, v in globals().items()
            if k.isupper() and k != "ROOT"}
