from controller import Robot, Keyboard, Display # Webots' Python API
import math
import numpy as np
import os

# Initialisation
robot = Robot()
timestep = int(robot.getBasicTimeStep())  # 64 ms, found in Scene tree (change there if needed)

# Robotis Turtlebot3 Burger constants
WHEEL_RADIUS = 0.033
WHEEL_SEPARATION = 0.160

# occupancy grid constants
CELL_SIZE = 0.025  # 2.5 cm resolution
GRID_SIZE = 256  # 256x256 cells aka 6.4m by 6.4m in world
GRID_ORIGIN = GRID_SIZE // 2  # index of cell that represents (0, 0) in the world

#occupancy grid update numbers
LOG_ODDS_OCCUPIED = 0.9  # cell hit addition
LOG_ODDS_FREE = 0.7  # cell clear subtract
LOG_ODDS_MIN = -5.0
LOG_ODDS_MAX = 5.0

#scan matching for pose correction
ENABLE_SCAN_MATCHING = True
SCAN_MATCH_XY_WINDOW = 0.04
SCAN_MATCH_XY_STEP = 0.02
SCAN_MATCH_THETA_WINDOW = math.radians(6.0)
SCAN_MATCH_THETA_STEP = math.radians(2.0)
SCAN_MATCH_MIN_HITS = 8  #min hits to make match

# occupancy grid array
# 0 = unknown, positive = evidence of occupied, negative = evidence of free space
occupancy_grid = np.zeros((GRID_SIZE, GRID_SIZE))

def world_to_grid(wx, wy):
    #Convert world-frame (x, y) in meters to (row, col) grid indices.
    col = int(GRID_ORIGIN + wx / CELL_SIZE)
    row = int(GRID_ORIGIN - wy / CELL_SIZE)
    return row, col


def in_bounds(row, col):
    #Guard against pose/beam pushing outside grid
    return 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE

#Bresenham Line Algorithm! return grid cells between robot and lidar beam hit
def bresenham_line(row0, col0, row1, col1):

    cells = []

    difference_row = abs(row1 - row0) # distance between robot and obstacle
    difference_col = abs(col1 - col0)

    # movement counts based on x or y axis and which direction
    row_step = 1 if row0 < row1 else -1
    col_step = 1 if col0 < col1 else -1

    row, col = row0, col0

    #wheter to move vertical or horizontal based on lidar path along grid
    if difference_col > difference_row:
        # line more horizontal than vertical-> step along columns
        err = difference_col / 2.0
        while col != col1:
            cells.append((row, col))
            err -= difference_row
            if err < 0:
                row += row_step
                err += difference_col
            col += col_step
    else:
        # line more vertical than horizontal -> step along rows
        err = difference_row / 2.0
        while row != row1:
            cells.append((row, col))
            err -= difference_col
            if err < 0:
                col += col_step
                err += difference_row
            row += row_step

    cells.append((row1, col1))  # endpoint (where obstacle is)
    return cells


def update_grid_with_beam(robot_row, robot_col, hit_row, hit_col, is_max_range):
    """trace one LIDAR beam onto occupancy grid.
    Cells along the beam get free-space evidence subtracted. The endpoint gets
    occupied evidence added. """

    cells = bresenham_line(robot_row, robot_col, hit_row, hit_col)

    #all cells except the last are free space the beam passed through
    for (r, c) in cells[:-1]:
        if in_bounds(r, c):
            occupancy_grid[r, c] -= LOG_ODDS_FREE
            occupancy_grid[r, c] = max(occupancy_grid[r, c], LOG_ODDS_MIN)

    #last cell is the beam endpoint
    end_row, end_col = cells[-1]
    if in_bounds(end_row, end_col):
        if is_max_range:
            # no confirmed obstacle here so marked as free space
            occupancy_grid[end_row, end_col] -= LOG_ODDS_FREE
            occupancy_grid[end_row, end_col] = max(occupancy_grid[end_row, end_col], LOG_ODDS_MIN)
        else:
            occupancy_grid[end_row, end_col] += LOG_ODDS_OCCUPIED
            occupancy_grid[end_row, end_col] = min(occupancy_grid[end_row, end_col], LOG_ODDS_MAX)


def score_pose(cand_x, cand_y, cand_theta, hit_ranges, hit_angles_rel):

    #where is the lidar device itself based on assumed robot position
    lidar_x = cand_x + LIDAR_OFFSET_X * math.cos(cand_theta)
    lidar_y = cand_y + LIDAR_OFFSET_X * math.sin(cand_theta)

    world_angles = cand_theta + hit_angles_rel #each lidar beam relative to robot pose
    #check if beam hits match current map points
    hit_xs = lidar_x + hit_ranges * np.cos(world_angles)
    hit_ys = lidar_y + hit_ranges * np.sin(world_angles)

    cols = (GRID_ORIGIN + hit_xs / CELL_SIZE).astype(int)
    rows = (GRID_ORIGIN - hit_ys / CELL_SIZE).astype(int)

    #drop points outside grid
    valid = (rows >= 0) & (rows < GRID_SIZE) & (cols >= 0) & (cols < GRID_SIZE)
    if not np.any(valid):
        return -np.inf

    return occupancy_grid[rows[valid], cols[valid]].sum()


def correct_pose(pose_guess, hit_ranges, hit_angles_rel):

    if hit_ranges.size < SCAN_MATCH_MIN_HITS:
        #minimum wall hits
        return pose_guess, -np.inf

    if not np.any(occupancy_grid):
        #map empty before first scan so can ignore
        return pose_guess, -np.inf

    gx, gy, gtheta = pose_guess

    best_score = -np.inf
    best_pose = pose_guess

    dthetas = np.arange(-SCAN_MATCH_THETA_WINDOW, SCAN_MATCH_THETA_WINDOW + 1e-9, SCAN_MATCH_THETA_STEP)
    dxs = np.arange(-SCAN_MATCH_XY_WINDOW, SCAN_MATCH_XY_WINDOW + 1e-9, SCAN_MATCH_XY_STEP)
    dys = np.arange(-SCAN_MATCH_XY_WINDOW, SCAN_MATCH_XY_WINDOW + 1e-9, SCAN_MATCH_XY_STEP)

    for dtheta in dthetas:
        cand_theta = gtheta + dtheta
        for dx in dxs:
            cand_x = gx + dx
            for dy in dys:
                cand_y = gy + dy
                score = score_pose(cand_x, cand_y, cand_theta, hit_ranges, hit_angles_rel)
                if score > best_score:
                    best_score = score
                    best_pose = (cand_x, cand_y, cand_theta)

    return best_pose, best_score

#Display added to see map creation during teleoperation
def render_grid_to_display():
    window = occupancy_grid
    if WINDOW_CELLS != DISPLAY_SIZE:
        factor = WINDOW_CELLS // DISPLAY_SIZE
        window = window.reshape(DISPLAY_SIZE, factor, DISPLAY_SIZE, factor).mean(axis=(1, 3))

    normalized = 128 - (window / LOG_ODDS_MAX) * 128
    normalized = np.clip(normalized, 0, 255).astype(np.uint8)

    rgb = np.stack([normalized, normalized, normalized], axis=-1)

    # robot is now ALWAYS exactly at the center pixel, by construction
    center = DISPLAY_SIZE // 2
    rgb[center, center] = [255, 0, 0]

    # Webots wants a flat byte string in BGRA order for imageNew
    bgra = np.zeros((DISPLAY_SIZE, DISPLAY_SIZE, 4), dtype=np.uint8)
    bgra[:, :, 0] = rgb[:, :, 2]  # B
    bgra[:, :, 1] = rgb[:, :, 1]  # G
    bgra[:, :, 2] = rgb[:, :, 0]  # R
    bgra[:, :, 3] = 255  # A

    image_ref = display.imageNew(bgra.tobytes(), Display.BGRA, GRID_SIZE, GRID_SIZE)
    display.imagePaste(image_ref, 0, 0, False)
    display.imageDelete(image_ref)

# saving map for Task 2 as array and image
def save_map():
    np.save(MAP_SAVE_PATH, occupancy_grid)
    print(f"Map array saved to {MAP_SAVE_PATH}")

    # matplotlib import
    import matplotlib.pyplot as plt

    #convert grid array to 3-tone image, based on log-odds evidence
    display_img = np.full(occupancy_grid.shape, 0.5)  # unknown grey
    display_img[occupancy_grid > 0.5] = 0.0  # occupied black
    display_img[occupancy_grid < -0.5] = 1.0  # free white

    plt.figure(figsize=(6, 6))
    plt.imshow(display_img, cmap='gray', vmin=0, vmax=1, origin='lower')
    plt.title('Occupancy Grid Map')
    plt.xlabel('Column')
    plt.ylabel('Row')
    plt.colorbar(label='0=occupied, 0.5=unknown, 1=free')
    plt.tight_layout()
    plt.savefig(MAP_IMAGE_PATH, dpi=150)
    plt.close()
    print(f"Map image saved to {MAP_IMAGE_PATH}")


# Robot wheel motors
left_motor = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')
left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

# robot wheel encoders for odometry
left_encoder = robot.getDevice('left wheel sensor')
right_encoder = robot.getDevice('right wheel sensor')
left_encoder.enable(timestep)
right_encoder.enable(timestep)

# Keyboard access
keyboard = Keyboard()
keyboard.enable(timestep)

# Robot LIDAR sensor
lidar = robot.getDevice('LDS-01')
lidar.enable(timestep)

LIDAR_FOV = lidar.getFov() # can do 360
LIDAR_NUM_BEAMS = lidar.getHorizontalResolution()
LIDAR_MAX_RANGE = lidar.getMaxRange() #3500mm
LIDAR_OFFSET_X = -0.03  # LDS-01 sits 3 cm behind the wheel axle
LIDAR_MIN_RANGE = lidar.getMinRange() #120mm

# lidar beams relative to robot direction
BEAM_INDEX = np.arange(LIDAR_NUM_BEAMS)
ANGLES_REL = LIDAR_FOV / 2.0 - (BEAM_INDEX + 0.5) * (LIDAR_FOV / LIDAR_NUM_BEAMS)

# Display (added to robot in extension slot)
display = robot.getDevice('map_display')
DISPLAY_UPDATE_EVERY = 1  #redraw map every step
#Display view constants
DISPLAY_SIZE = 256  # must match Display node's width/height in scene tree
WINDOW_CELLS = GRID_SIZE #for zooming out or in

# wheel speeds
BASE_SPEED = 6.0  #forward/backward speed (maxed out)
TURN_SPEED = 4.0  #turn speed

#starting position (0, 0, 0)
x = 0.0
y = 0.0
theta = 0.0

#prime the encoder "previous reading" before main loop starts
robot.step(timestep)
prev_left = left_encoder.getValue()
prev_right = right_encoder.getValue()

step_count = 0
DEBUG_PRINT_EVERY = 20  #check position every 20 steps

#output paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
MAP_DATA_DIR = os.path.join(PROJECT_ROOT, 'map_data')
MAP_SAVE_PATH = os.path.join(MAP_DATA_DIR, 'map.npy')
MAP_IMAGE_PATH = os.path.join(MAP_DATA_DIR, 'map.png')


#------------------------------------------
#    MAIN LOOP
#-------------------------------------
while robot.step(timestep) != -1:

    # Odometry update
    # distance given by each wheel movement
    current_left = left_encoder.getValue()
    current_right = right_encoder.getValue()

    difference_left = (current_left - prev_left) * WHEEL_RADIUS
    difference_right = (current_right - prev_right) * WHEEL_RADIUS

    prev_left = current_left
    prev_right = current_right

    #robot movement
    difference_center = (difference_left + difference_right) / 2.0
    #robot angle/rotation
    difference_theta = (difference_right - difference_left) / WHEEL_SEPARATION

    x += difference_center * math.cos(theta + difference_theta / 2.0)
    y += difference_center * math.sin(theta + difference_theta / 2.0)
    theta += difference_theta
    theta = math.atan2(math.sin(theta), math.cos(theta))  #wrapping to [-pi, pi]

    #x, y and theta above are the odometry guess for this step's pose.

    #lidar raw readings for step
    ranges = lidar.getRangeImage()
    ranges_arr = np.asarray(ranges)

    #beam hit potential obstacle in range
    true_hit = (np.isfinite(ranges_arr)
                      & (ranges_arr > LIDAR_MIN_RANGE + 1e-6)
                      & (ranges_arr < LIDAR_MAX_RANGE))
    match_ranges = ranges_arr[true_hit]
    match_angles_rel = ANGLES_REL[true_hit]

    #Scan-matching pose correction, fix odometry and map blur issue
    if ENABLE_SCAN_MATCHING:
        (x, y, theta), match_score = correct_pose((x, y, theta), match_ranges, match_angles_rel)

    # lidar- convert each beam into a world-frame hit point
    hit_points = []  #list of (hit_x, hit_y) world co-ords, one per beam

    lidar_x = x + LIDAR_OFFSET_X * math.cos(theta)
    lidar_y = y + LIDAR_OFFSET_X * math.sin(theta)
    robot_row, robot_col = world_to_grid(lidar_x, lidar_y)

    for i in range(LIDAR_NUM_BEAMS):
        beam_range = ranges[i]

        #skip invalid/no-return readings (inf, nan, >= max range) , no obstacle detected
        if math.isnan(beam_range):
            continue

        if beam_range <= LIDAR_MIN_RANGE + 1e-6:
            continue

        is_max_range = (not math.isfinite(beam_range)) or beam_range >= LIDAR_MAX_RANGE
        effective_range = LIDAR_MAX_RANGE if is_max_range else beam_range

        #angle of this beam relative to the robot's own facing direction
        angle_rel = LIDAR_FOV / 2.0 - (i + 0.5) * (LIDAR_FOV / LIDAR_NUM_BEAMS)
        angle_world = theta + angle_rel

        hit_x = lidar_x + effective_range * math.cos(angle_world)
        hit_y = lidar_y + effective_range * math.sin(angle_world)
        hit_points.append((hit_x, hit_y))

        hit_row, hit_col = world_to_grid(hit_x, hit_y)
        if in_bounds(robot_row, robot_col):
            update_grid_with_beam(robot_row, robot_col, hit_row, hit_col, is_max_range)

    #display update during driving
    if step_count % DISPLAY_UPDATE_EVERY == 0:
        render_grid_to_display()

    #Teleoperation controls
    left_speed = 0.0
    right_speed = 0.0

    key = keyboard.getKey()

    if key == ord('S'):
        save_map()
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

    #console output
    step_count += 1
    if step_count == 5:
        i_min = min(range(LIDAR_NUM_BEAMS),
                    key=lambda i: ranges[i] if math.isfinite(ranges[i]) else 1e9)
        a = -LIDAR_FOV / 2.0 + i_min * (LIDAR_FOV / LIDAR_NUM_BEAMS)
        print(f"MIRROR TEST: {ranges[i_min]:.2f} m at {math.degrees(theta + a):+.1f} deg")
    if step_count % DEBUG_PRINT_EVERY == 0:
        match_info = f" match_score={match_score:.1f}" if ENABLE_SCAN_MATCHING else ""
        print(f"step={step_count} sim_time={robot.getTime():.2f}s x={x:.3f} y={y:.3f}"
              f" theta={math.degrees(theta):.1f} deg hits={len(hit_points)}{match_info}")