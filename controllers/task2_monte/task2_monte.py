from controller import Robot, Supervisor, Keyboard, Display
import math
import os
import time
import numpy as np
from scipy.ndimage import distance_transform_edt

WHEEL_RADIUS = 0.033
WHEEL_SEPARATION = 0.160
ROBOT_RADIUS = 0.105   #robot body

CELL_SIZE = 0.025
GRID_SIZE = 256
GRID_ORIGIN = GRID_SIZE // 2

#Map interpretation thresholds
OCCUPIED_THRESHOLD = 0.5
FREE_THRESHOLD = -0.5

#Deliberatly capped the lidar view to stop instant localisation
LOCALISATION_FOV = math.pi   #180' view
NUM_BEAMS_USED = 36
MAX_USABLE_RANGE = 1.5     #lidar beam 1.5 metre length

LIKELIHOOD_TEMPER = 6.0 #fix overconfidence constant

#Gaussian constants
SIGMA_HIT = 0.10
Z_HIT = 0.95
Z_RAND = 0.05

# Particle filter constants
NUM_PARTICLES = 2000

#motion constraints
ALPHA1 = 0.10
ALPHA2 = 0.10
ALPHA3 = 0.10
ALPHA4 = 0.05

#Update gate
MIN_TRANS_UPDATE = 0.02 #every 2cm or 2'
MIN_ROT_UPDATE = math.radians(2.0)

#Resampling - only resample when effective sample size drops below half
RESAMPLE_ESS_FRACTION = 0.5

#recovery: augmented MCL

ALPHA_SLOW = 0.01
ALPHA_FAST = 0.10
MAX_RANDOM_FRACTION = 0.30

MIN_RANDOM_FRACTION = 0.05

CLUSTER_BIN_XY = 0.30
CLUSTER_BIN_THETA = math.pi / 4
CLUSTER_RADIUS_XY = 0.35
CLUSTER_RADIUS_THETA = math.pi / 3
CONVERGENCE_WEIGHT = 0.60

#Random particle cloud
RANDOM_SEED = 1 #None for random cloud and set number for fixed cloud.
RNG = np.random.default_rng(RANDOM_SEED)

#robot speeds
BASE_SPEED = 6.0
TURN_SPEED = 4.0

#file paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
MAP_DATA_DIR = os.path.join(PROJECT_ROOT, 'map_data')
MAP_LOAD_PATH = os.path.join(MAP_DATA_DIR, 'map.npy')

#co-ord conversions
def world_to_grid(wx, wy):
    col = int(GRID_ORIGIN + wx / CELL_SIZE)
    row = int(GRID_ORIGIN - wy / CELL_SIZE)
    return row, col

#Load map from task 1
def load_occupancy_map(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find the map at {path}\n"
            f"Run task1_mapping.py first and press 'S' to save map.npy, "
        )
    log_odds = np.load(path)

    occupied = log_odds > OCCUPIED_THRESHOLD
    free = log_odds < FREE_THRESHOLD
    known = occupied | free

    return occupied, free, known

def compute_distance_field(occupied):
    if not occupied.any():
        raise ValueError("The loaded map contains no occupied cells at all. "
                         "Check OCCUPIED_THRESHOLD against your saved values.")

    dist_cells = distance_transform_edt(~occupied)

    return dist_cells * CELL_SIZE

#Particle filter initialisation

def wrap_angle(a):
    #change any angle into [-pi,pi]
    return np.arctan2(np.sin(a), np.cos(a))

def initialise_particles(n):
    idx = RNG.integers(0, len(VALID_ROWS), size=n)
    rows = VALID_ROWS[idx]
    cols = VALID_COLS[idx]

    xs = (cols - GRID_ORIGIN) * CELL_SIZE + RNG.uniform(-CELL_SIZE / 2, CELL_SIZE / 2, n)
    ys = (GRID_ORIGIN - rows) * CELL_SIZE + RNG.uniform(-CELL_SIZE / 2, CELL_SIZE / 2, n)
    thetas = RNG.uniform(-math.pi, math.pi, n)

    return np.column_stack((xs, ys, thetas))

#Particle filter motion model

def sample_motion_model(particles, d_rot1, d_trans, d_rot2):
    n = len(particles)

    sigma_rot1 = ALPHA1 * abs(d_rot1) + ALPHA2 * abs(d_trans)
    sigma_trans = ALPHA3 * abs(d_trans) + ALPHA4 * (abs(d_rot1) + abs(d_rot2))
    sigma_rot2 = ALPHA1 * abs(d_rot2) + ALPHA2 * abs(d_trans)

    noisy_rot1 = d_rot1 - (RNG.normal(0, sigma_rot1, n)
                           if sigma_rot1 > 0 else 0.0)
    noisy_trans = d_trans - (RNG.normal(0, sigma_trans, n)
                             if sigma_trans > 0 else 0.0)
    noisy_rot2 = d_rot2 - (RNG.normal(0, sigma_rot2, n)
                           if sigma_rot2 > 0 else 0.0)

    theta = particles[:, 2]
    new_x = particles[:, 0] + noisy_trans * np.cos(theta + noisy_rot1)
    new_y = particles[:, 1] + noisy_trans * np.sin(theta + noisy_rot1)
    new_theta = wrap_angle(theta + noisy_rot1 + noisy_rot2)

    return np.column_stack((new_x, new_y, new_theta))


def decompose_odometry(dx, dy, dtheta, prev_theta):
    trans = math.hypot(dx, dy)

    if trans < 1e-4:
        return 0.0, 0.0, wrap_angle(dtheta)

    rot1 = wrap_angle(math.atan2(dy, dx) - prev_theta)

    if abs(rot1) > math.pi / 2:
        rot1 = wrap_angle(rot1 - math.pi)
        trans = -trans

    rot2 = wrap_angle(dtheta - rot1)
    return rot1, trans, rot2

# particle filter pose estimating

def estimate_pose(particles, weights):
    bx = np.floor(particles[:, 0] / CLUSTER_BIN_XY).astype(np.int64)
    by = np.floor(particles[:, 1] / CLUSTER_BIN_XY).astype(np.int64)
    bt = np.floor(wrap_angle(particles[:, 2]) / CLUSTER_BIN_THETA).astype(np.int64)
    key = ((bx + 4096) * 8192 + (by + 4096)) * 32 + (bt + 8)

    uniq, inverse = np.unique(key, return_inverse=True)
    inverse = inverse.ravel()
    bin_weight = np.bincount(inverse, weights=weights, minlength=len(uniq))
    seed = inverse == int(np.argmax(bin_weight))

    sw = weights[seed]
    if sw.sum() <= 0:
        sw = np.ones_like(sw)
    cx = float(np.average(particles[seed, 0], weights=sw))
    cy = float(np.average(particles[seed, 1], weights=sw))
    ct = float(math.atan2(np.average(np.sin(particles[seed, 2]), weights=sw),
                          np.average(np.cos(particles[seed, 2]), weights=sw)))

    near = ((np.hypot(particles[:, 0] - cx, particles[:, 1] - cy)
             < CLUSTER_RADIUS_XY)
            & (np.abs(wrap_angle(particles[:, 2] - ct)) < CLUSTER_RADIUS_THETA))

    cluster_weight = float(weights[near].sum())
    if cluster_weight <= 0:
        return cx, cy, ct, 0.0

    w = weights[near]
    est_x = float(np.average(particles[near, 0], weights=w))
    est_y = float(np.average(particles[near, 1], weights=w))
    est_theta = float(math.atan2(np.average(np.sin(particles[near, 2]), weights=w),
                                 np.average(np.cos(particles[near, 2]), weights=w)))
    return est_x, est_y, est_theta, cluster_weight


def effective_sample_size(weights):

    return 1.0 / float(np.sum(weights ** 2))

def compute_weights(particles, scan, scan_valid):

    px     = particles[:, 0]
    py     = particles[:, 1]
    ptheta = particles[:, 2]


    lidar_x = px + LIDAR_OFFSET_X * np.cos(ptheta)
    lidar_y = py + LIDAR_OFFSET_X * np.sin(ptheta)


    cos_t = np.cos(ptheta)[:, None]
    sin_t = np.sin(ptheta)[:, None]
    beam_cos_w = cos_t * BEAM_COS - sin_t * BEAM_SIN
    beam_sin_w = sin_t * BEAM_COS + cos_t * BEAM_SIN


    endpoint_x = lidar_x[:, None] + scan[None, :] * beam_cos_w
    endpoint_y = lidar_y[:, None] + scan[None, :] * beam_sin_w


    cols = (GRID_ORIGIN + endpoint_x / CELL_SIZE).astype(np.int32)
    rows = (GRID_ORIGIN - endpoint_y / CELL_SIZE).astype(np.int32)


    in_grid = ((rows >= 0) & (rows < GRID_SIZE) &
               (cols >= 0) & (cols < GRID_SIZE))

    rows_c = np.clip(rows, 0, GRID_SIZE - 1)
    cols_c = np.clip(cols, 0, GRID_SIZE - 1)
    dist = distance_field[rows_c, cols_c]


    log_p_hit  = -0.5 * (dist / SIGMA_HIT) ** 2
    log_p_rand = math.log(1.0 / MAX_USABLE_RANGE)
    a = log_p_hit  + math.log(Z_HIT)
    b = log_p_rand + math.log(Z_RAND)
    m = np.maximum(a, b)
    log_mix = m + np.log(np.exp(a - m) + np.exp(b - m))   # (N, B)


    usable = in_grid & map_known[rows_c, cols_c]
    log_mix = np.where(usable, log_mix, b)
    raw_log = np.where(scan_valid[None, :], log_mix, 0.0).sum(axis=1)


    n_valid = int(scan_valid.sum())
    log_weights = raw_log / LIKELIHOOD_TEMPER

    if n_valid > 0:
        w_avg = float(np.mean(np.exp(raw_log / n_valid)))
    else:
        w_avg = 0.0

    return log_weights, w_avg, n_valid

def normalise_log_weights(log_weights):

    n = len(log_weights)

    finite = np.isfinite(log_weights)
    if not finite.any():
        return np.full(n, 1.0 / n), False

    shifted = log_weights - np.max(log_weights[finite])
    shifted = np.where(finite, shifted, -np.inf)

    weights = np.exp(shifted)
    total = weights.sum()

    if not np.isfinite(total) or total <= 0.0:
        return np.full(n, 1.0 / n), False

    return weights / total, True

def systematic_resample(weights):

    n = len(weights)
    positions = RNG.uniform(0.0, 1.0 / n) + np.arange(n) / n
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0

    return np.searchsorted(cumulative, positions).astype(np.intp)

#Robot and device setup

try:
    robot = Supervisor()
    robot_node = robot.getSelf()
    _probe = robot_node.getPosition() if robot_node is not None else None
    HAS_GROUND_TRUTH = (_probe is not None
                        and len(_probe) == 3
                        and all(math.isfinite(v) for v in _probe))
except Exception:
    robot = Robot()
    robot_node = None
    HAS_GROUND_TRUTH = False

timestep = int(robot.getBasicTimeStep())

left_motor = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')
left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

left_encoder = robot.getDevice('left wheel sensor')
right_encoder = robot.getDevice('right wheel sensor')
left_encoder.enable(timestep)
right_encoder.enable(timestep)

keyboard = Keyboard()
keyboard.enable(timestep)

lidar = robot.getDevice('LDS-01')
lidar.enable(timestep)
LIDAR_FOV = lidar.getFov()
LIDAR_NUM_BEAMS = lidar.getHorizontalResolution()
LIDAR_MAX_RANGE = lidar.getMaxRange()
LIDAR_OFFSET_X = -0.03
LIDAR_MIN_RANGE = lidar.getMinRange()

if LOCALISATION_FOV > LIDAR_FOV + 1e-3:
    raise ValueError(f"LOCALISATION_FOV ({math.degrees(LOCALISATION_FOV):.0f} "
                     f"deg) exceeds the sensor's FOV "
                     f"({math.degrees(LIDAR_FOV):.0f} deg).")

LOCALISATION_FOV = min(LOCALISATION_FOV, LIDAR_FOV)

_target_angles = np.linspace(-LOCALISATION_FOV / 2.0,
                             LOCALISATION_FOV / 2.0,
                             NUM_BEAMS_USED, endpoint=False)

ALL_BEAM_ANGLES = wrap_angle(LIDAR_FOV / 2.0
                             - (np.arange(LIDAR_NUM_BEAMS) + 0.5)
                             * (LIDAR_FOV / LIDAR_NUM_BEAMS))

_diff = wrap_angle(ALL_BEAM_ANGLES[None, :] - _target_angles[:, None])
BEAM_INDICES = np.argmin(np.abs(_diff), axis=1)
BEAM_ANGLES = ALL_BEAM_ANGLES[BEAM_INDICES]

BEAM_COS = np.cos(BEAM_ANGLES)
BEAM_SIN = np.sin(BEAM_ANGLES)

display = robot.getDevice('map_display')


def get_ground_truth_pose():
    if not HAS_GROUND_TRUTH:
        return None

    pos = robot_node.getPosition()
    orient = robot_node.getOrientation()

    true_x = pos[0]
    true_y = pos[1]
    true_theta = math.atan2(orient[3], orient[0])
    return true_x, true_y, true_theta

#Display

_BG_CACHE = None


def render_map_to_display(particles=None, estimate=None):

    global _BG_CACHE

    if _BG_CACHE is None:
        img = np.full((GRID_SIZE, GRID_SIZE), 160, dtype=np.uint8)
        img[map_free] = 255
        img[map_occupied] = 0
        _BG_CACHE = np.stack([img, img, img], axis=-1)

    rgb = _BG_CACHE.copy()

    def to_pixel(wx, wy):
        """Scalar world -> display pixel, or None if outside the view."""
        r, c = world_to_grid(wx, wy)
        if 0 <= r < DISPLAY_H and 0 <= c < DISPLAY_W:
            return r, c
        return None

    if particles is not None and len(particles):
        rows = (GRID_ORIGIN - particles[:, 1] / CELL_SIZE).astype(np.int32)
        cols = (GRID_ORIGIN + particles[:, 0] / CELL_SIZE).astype(np.int32)
        keep = ((rows >= 0) & (rows < DISPLAY_H)
                & (cols >= 0) & (cols < DISPLAY_W))
        rgb[rows[keep], cols[keep]] = [40, 90, 255]

    if estimate is not None:
        converged = len(estimate) > 3 and estimate[3] >= CONVERGENCE_WEIGHT
        colour = [255, 0, 0] if converged else [255, 170, 0]

        for d in np.linspace(0.06, 0.22, 12):
            p = to_pixel(estimate[0] + d * math.cos(estimate[2]),
                         estimate[1] + d * math.sin(estimate[2]))
            if p:
                rgb[p[0], p[1]] = colour

        p = to_pixel(estimate[0], estimate[1])
        if p:
            r0 = max(p[0] - 1, 0); r1 = min(p[0] + 2, DISPLAY_H)
            c0 = max(p[1] - 1, 0); c1 = min(p[1] + 2, DISPLAY_W)
            rgb[r0:r1, c0:c1] = colour

    bgra = np.zeros((DISPLAY_H, DISPLAY_W, 4), dtype=np.uint8)
    bgra[:, :, 0] = rgb[:, :, 2]
    bgra[:, :, 1] = rgb[:, :, 1]
    bgra[:, :, 2] = rgb[:, :, 0]
    bgra[:, :, 3] = 255

    ref = display.imageNew(bgra.tobytes(), Display.BGRA, DISPLAY_W, DISPLAY_H)
    display.imagePaste(ref, 0, 0, False)
    display.imageDelete(ref)



map_occupied, map_free, map_known = load_occupancy_map(MAP_LOAD_PATH)
print(f"Loaded map from {MAP_LOAD_PATH}")

distance_field = compute_distance_field(map_occupied)
DISPLAY_W = display.getWidth()
DISPLAY_H = display.getHeight()

if DISPLAY_W != GRID_SIZE or DISPLAY_H != GRID_SIZE:
    raise ValueError(f"Display is {DISPLAY_W}x{DISPLAY_H} but the grid is "
                     f"{GRID_SIZE}x{GRID_SIZE}. Set the Display node's width "
                     f"and height to {GRID_SIZE} in the .wbt file.")

print(f"Display: {DISPLAY_W}x{DISPLAY_H} px, 1:1 with the grid")

print(f"  likelihood field built, "
      f"max distance {distance_field.max():.2f} m")


valid_pose_mask = (map_free
                   & ~map_occupied
                   & (distance_field >= ROBOT_RADIUS))
VALID_ROWS, VALID_COLS = np.nonzero(valid_pose_mask)
print(f"  valid particle spawn cells: {len(VALID_ROWS)} "
      f"(of {int(map_free.sum())} free, after {ROBOT_RADIUS*100:.0f} cm "
      f"clearance)")

if len(VALID_ROWS) == 0:
    raise ValueError("No valid free cells to place particles in. "
                     "Check FREE_THRESHOLD against your saved map values.")

_spawn_clearance = distance_field[valid_pose_mask]
_blind_fraction = float((_spawn_clearance > MAX_USABLE_RANGE).mean())
print(f"  poses with NO obstacle within the {MAX_USABLE_RANGE:.1f} m cap: "
      f"{_blind_fraction * 100:.1f}% of valid poses")
print(f"  median clearance {np.median(_spawn_clearance):.2f} m, "
      f"max {_spawn_clearance.max():.2f} m")

print(f"LIDAR hardware : {LIDAR_NUM_BEAMS} beams, "
      f"FOV {math.degrees(LIDAR_FOV):.0f} deg, "
      f"max range {LIDAR_MAX_RANGE:.2f} m")
print(f"Localisation   : {NUM_BEAMS_USED} beams across a "
      f"{math.degrees(LOCALISATION_FOV):.0f} deg forward wedge, "
      f"capped at {MAX_USABLE_RANGE:.2f} m")
print(f"  beam angles {math.degrees(BEAM_ANGLES[0]):+.1f} to "
      f"{math.degrees(BEAM_ANGLES[-1]):+.1f} deg, "
      f"spacing {math.degrees(BEAM_ANGLES[1] - BEAM_ANGLES[0]):.2f} deg")
print(f"Ground truth available: {HAS_GROUND_TRUTH}")
if not HAS_GROUND_TRUTH:
    print("  (set 'supervisor TRUE' on the robot node to enable error plots)")

robot.step(timestep)
prev_left = left_encoder.getValue()
prev_right = right_encoder.getValue()

_start_pose = get_ground_truth_pose()
if _start_pose is not None:
    odom_x, odom_y, odom_theta = _start_pose
    print(f"Odometry seeded from ground truth: ({odom_x:+.2f}, {odom_y:+.2f}, "
          f"{math.degrees(odom_theta):+.0f} deg)")
else:
    odom_x, odom_y, odom_theta = 0.0, 0.0, 0.0
    print("No ground truth available: odometry starts at the world origin.")

last_update_x = odom_x
last_update_y = odom_y
last_update_theta = odom_theta

#Particle cloud
particles = initialise_particles(NUM_PARTICLES)

weights = np.full(NUM_PARTICLES, 1.0 / NUM_PARTICLES)

w_slow = 0.0
w_fast = 0.0

print(f"Initialised {NUM_PARTICLES} particles")
print("Controls: arrows = drive, R = reinitialise cloud")


update_count = 0
resample_count = 0
inject_count = 0
DEBUG_PRINT_EVERY = 20


# ===================================
# Main Loop!
# ======================
while robot.step(timestep) != -1:

    #odometry update
    current_left = left_encoder.getValue()
    current_right = right_encoder.getValue()

    difference_left = (current_left - prev_left) * WHEEL_RADIUS
    difference_right = (current_right - prev_right) * WHEEL_RADIUS

    prev_left = current_left
    prev_right = current_right

    difference_center = (difference_left + difference_right) / 2.0
    difference_theta = (difference_right - difference_left) / WHEEL_SEPARATION

    odom_x += difference_center * math.cos(odom_theta + difference_theta / 2.0)
    odom_y += difference_center * math.sin(odom_theta + difference_theta / 2.0)
    odom_theta += difference_theta
    odom_theta = math.atan2(math.sin(odom_theta), math.cos(odom_theta))


    ranges = lidar.getRangeImage()
    scan = np.array([ranges[i] for i in BEAM_INDICES], dtype=np.float64)


    scan_valid = (np.isfinite(scan)
                  & (scan > LIDAR_MIN_RANGE + 1e-6)
                  & (scan < MAX_USABLE_RANGE))

    scan = np.clip(np.nan_to_num(scan, nan=MAX_USABLE_RANGE,
                                 posinf=MAX_USABLE_RANGE),
                   0.0, MAX_USABLE_RANGE)


    #particle filter
    #Movement accumulated since lastupdate
    delta_x = odom_x - last_update_x
    delta_y = odom_y - last_update_y
    delta_theta = wrap_angle(odom_theta - last_update_theta)

    moved_enough = (math.hypot(delta_x, delta_y) >= MIN_TRANS_UPDATE
                    or abs(delta_theta) >= MIN_ROT_UPDATE)

    if moved_enough:
        _t0 = time.perf_counter()
        d_rot1, d_trans, d_rot2 = decompose_odometry(
            delta_x, delta_y, delta_theta, last_update_theta)

        particles = sample_motion_model(particles, d_rot1, d_trans, d_rot2)

        obs_log_weights, w_avg, n_valid_beams = compute_weights(
            particles, scan, scan_valid)

        ess = float(NUM_PARTICLES)
        p_random = 0.0
        n_random = 0

        if n_valid_beams == 0:

            pass
        else:
            with np.errstate(divide='ignore'):
                log_weights = np.log(weights) + obs_log_weights


            weights, weights_ok = normalise_log_weights(log_weights)
            if not weights_ok:
                print(f"WARNING: unusable observation at update "
                      f"{update_count}, weights reset to uniform")


            if w_slow <= 0.0:
                w_slow = w_fast = w_avg
            else:
                w_slow += ALPHA_SLOW * (w_avg - w_slow)
                w_fast += ALPHA_FAST * (w_avg - w_fast)

            if w_slow > 0.0:
                p_random = max(0.0, 1.0 - w_fast / w_slow)
                if p_random < MIN_RANDOM_FRACTION:
                    p_random = 0.0
                p_random = min(p_random, MAX_RANDOM_FRACTION)
                n_random = int(round(p_random * NUM_PARTICLES))


            ess = effective_sample_size(weights)
            need_resample = (ess < RESAMPLE_ESS_FRACTION * NUM_PARTICLES
                             or n_random > 0)

            if need_resample:
                particles = particles[systematic_resample(weights)]
                weights = np.full(NUM_PARTICLES, 1.0 / NUM_PARTICLES)
                resample_count += 1

                if n_random > 0:
                    slots = RNG.choice(NUM_PARTICLES, n_random,
                                             replace=False)
                    particles[slots] = initialise_particles(n_random)

                    w_slow = 0.0
                    w_fast = 0.0
                    inject_count += 1
                    print(f"RECOVERY: injected {n_random} random particles "
                          f"({p_random * 100:.0f}%) at update {update_count}")

        last_update_x = odom_x
        last_update_y = odom_y
        last_update_theta = odom_theta
        update_count += 1

        est = estimate_pose(particles, weights)
        update_ms = (time.perf_counter() - _t0) * 1000.0

        truth = get_ground_truth_pose()
        spread = float(np.std(particles[:, 0]) + np.std(particles[:, 1]))
        converged = est[3] >= CONVERGENCE_WEIGHT

        if truth is not None:
            pos_err = math.hypot(est[0] - truth[0], est[1] - truth[1])
            head_err = math.degrees(abs(wrap_angle(est[2] - truth[2])))
            odom_err = math.hypot(odom_x - truth[0], odom_y - truth[1])
        else:
            pos_err = head_err = odom_err = float('nan')


        if update_count % DEBUG_PRINT_EVERY == 0:
            msg = (f"upd={update_count} est=({est[0]:+.2f},{est[1]:+.2f},"
                   f"{math.degrees(est[2]):+.0f}deg) "
                   f"cluster={est[3] * 100:.0f}% "
                   f"{'CONV' if converged else 'split'} "
                   f"odom=({odom_x:+.2f},{odom_y:+.2f}) "
                   f"spread={spread:.2f} ESS={ess:.0f} "
                   f"beams={n_valid_beams} rs={resample_count} "
                   f"inj={inject_count} {update_ms:.1f}ms")
            if truth is not None:
                msg += (f" truth=({truth[0]:+.2f},{truth[1]:+.2f},"
                        f"{math.degrees(truth[2]):+.0f}deg) err={pos_err:.2f}m"
                        f" head_err={head_err:.0f}deg"
                        f" odom_err={odom_err:.2f}m")
            print(msg)
    else:
        est = estimate_pose(particles, weights)

    render_map_to_display(particles=particles, estimate=est)

    #Teleoperation
    left_speed = 0.0
    right_speed = 0.0

    key = keyboard.getKey()
    if key == ord('R'):
        particles = initialise_particles(NUM_PARTICLES)
        weights = np.full(NUM_PARTICLES, 1.0 / NUM_PARTICLES)
        w_slow = 0.0
        w_fast = 0.0
        print("Particle cloud reinitialised")
    elif key == Keyboard.UP:
        left_speed = BASE_SPEED
        right_speed = BASE_SPEED
    elif key == Keyboard.DOWN:
        left_speed = -BASE_SPEED
        right_speed = -BASE_SPEED
    elif key == Keyboard.LEFT:
        left_speed = -TURN_SPEED
        right_speed = TURN_SPEED
    elif key == Keyboard.RIGHT:
        left_speed = TURN_SPEED
        right_speed = -TURN_SPEED

    left_motor.setVelocity(left_speed)
    right_motor.setVelocity(right_speed)