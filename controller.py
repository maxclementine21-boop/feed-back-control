# ============================================================
# AERO60492 Coursework 3 - Feedback Control
# Controller method:
#   1) Cascade PID structure:
#      - outer loop: position error -> desired world-frame velocity
#      - inner loop: velocity error -> world-frame velocity command
#      - yaw loop: wrapped yaw error -> yaw-rate command
#   2) Axis transformation:
#      - x/y world-frame command is rotated into the UAV local/control frame
#   3) Optional wind disturbance compensation:
#      - only active when wind_enabled == True
#      - adds a small horizontal PD correction and a slow learned bias
#      - no-wind behaviour remains the original tuned cascade PID
#
# Keep wind_flag False for final submission unless wind-on accuracy is acceptable.
# This protects the already stable no-wind performance.
# ============================================================

wind_flag = False

import numpy as np
import csv

# ------------------------------------------------------------
# Optional debugging switches.
# For final submission, these can stay False to avoid unnecessary file I/O.
# Turn them True only when collecting evidence for the video.
# ------------------------------------------------------------
ENABLE_CSV_LOG = False
ENABLE_PERFORMANCE_PRINT = False


# ============================================================
# Utility functions
# ============================================================

def wrap_to_pi(angle):
    """Wrap angle to [-pi, pi] so yaw control always takes the shortest turn."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def clamp(value, low, high):
    """Limit a scalar command to the allowed range."""
    return np.clip(value, low, high)


def log_to_csv(initialized, fname, run_id,
               t, x, y, z, yaw,
               tx, ty, tz, tyaw,
               ex, ey, ez, eyaw,
               position_error,
               vx_est, vy_est, vz_est, yaw_rate_est,
               vx_ref, vy_ref, vz_ref,
               vx_cmd, vy_cmd, vz_cmd, yaw_rate_cmd):
    """
    Optional CSV logger for plots and video evidence.

    The columns are intentionally kept close to the experiment log format:
    actual pose, target pose, tracking errors, estimated velocities,
    reference velocities, and final command outputs.

    PID internal variables are not logged here because they are mainly useful
    for debugging. This cleaner format is easier to compare with the real
    Tello/Vicon experiment CSV.
    """
    if not ENABLE_CSV_LOG:
        return initialized, fname

    if not initialized:
        fname = f"sim_controller_log_{run_id}.csv"

        with open(fname, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "time",
                "x", "y", "z", "yaw",
                "tx", "ty", "tz", "tyaw",
                "ex", "ey", "ez",
                "yaw_error", "position_error",
                "vx_est", "vy_est", "vz_est", "yaw_rate_est",
                "vx_ref", "vy_ref", "vz_ref",
                "vx_cmd", "vy_cmd", "vz_cmd", "yaw_rate_cmd",
            ])
        initialized = True

    with open(fname, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            t,
            x, y, z, yaw,
            tx, ty, tz, tyaw,
            ex, ey, ez,
            eyaw, position_error,
            vx_est, vy_est, vz_est, yaw_rate_est,
            vx_ref, vy_ref, vz_ref,
            vx_cmd, vy_cmd, vz_cmd, yaw_rate_cmd,
        ])

    return initialized, fname

def compute_performance(data):
    """Optional 10-second measurement-window performance printout."""
    if not ENABLE_PERFORMANCE_PRINT:
        return

    pos = np.array([d[0] for d in data])
    yaw = np.array([d[1] for d in data])

    pos_mean = pos.mean()
    pos_std = pos.std()
    yaw_mean = yaw.mean()
    yaw_std = yaw.std()

    print("\n=== PERFORMANCE METRICS ===")
    print(f"Position Mean Error: {pos_mean:.5f} m")
    print(f"Position Std Dev   : {pos_std:.5f} m")
    print(f"Yaw Mean Error     : {yaw_mean:.5f} rad")
    print(f"Yaw Std Dev        : {yaw_std:.5f} rad")

    print("\n=== REQUIREMENTS ===")
    print(f"Pos mean < 0.01 m   : {'PASS' if pos_mean < 0.01 else 'FAIL'}")
    print(f"Pos std  < 0.01 m   : {'PASS' if pos_std < 0.01 else 'FAIL'}")
    print(f"Yaw mean < 0.01 rad : {'PASS' if yaw_mean < 0.01 else 'FAIL'}")
    print(f"Yaw std  < 0.001 rad: {'PASS' if yaw_std < 0.001 else 'FAIL'}")


# ============================================================
# Controller states
# ============================================================

# Time/state history used for velocity estimation.
x_log = [0.0]
y_log = [0.0]
z_log = [1.0]
yaw_log = [0.0]
t_log = [0.0]

# Optional logs for debugging.
vref_x_log = [0.0]
vref_y_log = [0.0]
vref_z_log = [0.0]
vx_meas_log = [0.0]
vy_meas_log = [0.0]
vz_meas_log = [0.0]

# Outer position loop integrators and previous errors.
ix_pos = iy_pos = iz_pos = 0.0
ex_prev = ey_prev = ez_prev = 0.0

# Inner velocity loop integrators and previous errors.
ix_vel = iy_vel = iz_vel = 0.0
evx_prev = evy_prev = evz_prev = 0.0

# Yaw PID states.
iyaw = 0.0
eyaw_prev = 0.0

# Wind compensation states.
# These are used only when wind_enabled is True.
# The bias is kept across target changes because wind is a persistent disturbance.
wind_bias_x = 0.0
wind_bias_y = 0.0
wind_ex_filt = 0.0
wind_ey_filt = 0.0
wind_dex_filt = 0.0
wind_dey_filt = 0.0
prev_wind_enabled = False

# Measurement-window states for optional performance checks.
csv_initialized = False
csv_filename = None
measurement_active = False
measurement_start_time = None
measurement_data = []
prev_target = None


# ============================================================
# Tuned controller gains
# ============================================================

# Ziegler-Nichols style values used to tune the velocity loop.
Ku = 1.12
Tu = 3.6034 - 1.9695

run_id = 1

# Outer loop: position error -> desired velocity.
# A proportional-only outer loop gave the best no-wind precision in testing.
Kp_pos = 1.0
Ki_pos = 0.0
Kd_pos = 0.0

# Inner loop: desired velocity tracking.
# This forms the second PID layer, so the overall method is a cascade PID.
Kp_vel = 0.6 * Ku
Ki_vel = (1.2 * Ku) / Tu
Kd_vel = (0.075 * Ku * Tu)

# Vertical velocity loop.
Kp_z_vel = 0.4
Ki_z_vel = 0.5
Kd_z_vel = 0.0

# Vertical outer loop.
Kp_z = 1.0
Ki_z = 0.0
Kd_z = 0.0

# Yaw loop.
Kp_yaw = 4.0
Ki_yaw = 0.0
Kd_yaw = 0.0


# ============================================================
# Optional wind-only compensation parameters
# ============================================================
# These values are intentionally limited. The aim is to try to improve wind
# robustness without changing the excellent no-wind behaviour.
WIND_COMPENSATION = True

# Extra horizontal PD action when wind is enabled.
WIND_EXTRA_KP_XY = 1.40
WIND_EXTRA_KD_XY = 0.55

# Low-pass filter and clamp for derivative action.
WIND_DERIV_TAU = 0.25
WIND_DERIV_LIMIT = 2.0

# Slow bias learning to reduce steady wind offset.
WIND_BIAS_KI_XY = 0.08
WIND_BIAS_LIMIT = 0.10
WIND_LEARN_AFTER = 7.0
WIND_LEARN_RADIUS = 0.35
WIND_LEAK = 0.9995

# Final safety clamp for the wind-modified horizontal velocity reference.
WIND_VREF_LIMIT_XY = 4.0


# ============================================================
# Main controller function
# ============================================================

def controller(state, target_pos, dt, wind_enabled=False):
    global x_log, y_log, z_log, yaw_log, t_log
    global vref_x_log, vref_y_log, vref_z_log
    global vx_meas_log, vy_meas_log, vz_meas_log

    global ix_pos, iy_pos, iz_pos
    global ex_prev, ey_prev, ez_prev
    global ix_vel, iy_vel, iz_vel
    global evx_prev, evy_prev, evz_prev
    global iyaw, eyaw_prev

    global wind_bias_x, wind_bias_y
    global wind_ex_filt, wind_ey_filt
    global wind_dex_filt, wind_dey_filt
    global prev_wind_enabled

    global csv_initialized, csv_filename
    global measurement_active, measurement_start_time, measurement_data
    global prev_target

    x, y, z, roll, pitch, yaw = state
    tx, ty, tz, tyaw = target_pos

    # --------------------------------------------------------
    # Time and state history.
    # --------------------------------------------------------
    t_log.append(t_log[-1] + dt)
    x_log.append(x)
    y_log.append(y)
    z_log.append(z)
    yaw_log.append(yaw)

    # --------------------------------------------------------
    # Target-change reset.
    # Reset controller memories that should not carry over between waypoints.
    # Keep the wind bias because the disturbance itself normally persists.
    # --------------------------------------------------------
    target_changed = prev_target is None or tuple(target_pos) != tuple(prev_target)

    if target_changed:
        measurement_active = True
        measurement_start_time = t_log[-1]
        measurement_data = []

        ix_pos = iy_pos = iz_pos = 0.0
        ix_vel = iy_vel = iz_vel = 0.0
        iyaw = 0.0

        wind_ex_filt = 0.0
        wind_ey_filt = 0.0
        wind_dex_filt = 0.0
        wind_dey_filt = 0.0

        ex_prev = tx - x
        ey_prev = ty - y
        ez_prev = tz - z

        evx_prev = 0.0
        evy_prev = 0.0
        evz_prev = 0.0

        eyaw_prev = wrap_to_pi(tyaw - yaw)

    prev_target = target_pos

    # --------------------------------------------------------
    # Wind on/off reset.
    # Reset learned bias only when wind is toggled, not at every target.
    # --------------------------------------------------------
    if wind_enabled != prev_wind_enabled:
        wind_bias_x = 0.0
        wind_bias_y = 0.0
        wind_ex_filt = 0.0
        wind_ey_filt = 0.0
        wind_dex_filt = 0.0
        wind_dey_filt = 0.0
        prev_wind_enabled = wind_enabled

    # --------------------------------------------------------
    # Measured velocity estimate from position history.
    # --------------------------------------------------------
    if len(x_log) >= 2 and dt > 0:
        vx_meas = (x_log[-1] - x_log[-2]) / dt
        vy_meas = (y_log[-1] - y_log[-2]) / dt
        vz_meas = (z_log[-1] - z_log[-2]) / dt
        yaw_rate_est = wrap_to_pi(yaw_log[-1] - yaw_log[-2]) / dt
    else:
        vx_meas = vy_meas = vz_meas = 0.0
        yaw_rate_est = 0.0

    vx_meas_log.append(vx_meas)
    vy_meas_log.append(vy_meas)
    vz_meas_log.append(vz_meas)

    # --------------------------------------------------------
    # Outer loop: position PID.
    # Converts position error into desired world-frame velocity.
    # --------------------------------------------------------
    ex = tx - x
    ey = ty - y
    ez = tz - z

    dex = (ex - ex_prev) / dt if dt > 0 else 0.0
    dey = (ey - ey_prev) / dt if dt > 0 else 0.0
    dez = (ez - ez_prev) / dt if dt > 0 else 0.0

    ix_pos += ex * dt
    iy_pos += ey * dt
    iz_pos += ez * dt

    vref_x = Kp_pos * ex + Ki_pos * ix_pos + Kd_pos * dex
    vref_y = Kp_pos * ey + Ki_pos * iy_pos + Kd_pos * dey
    vref_z = Kp_z * ez + Ki_z * iz_pos + Kd_z * dez

    # --------------------------------------------------------
    # Optional wind-only fine correction.
    # This block is not used in normal no-wind testing.
    # It adds limited horizontal damping and slow bias learning.
    # --------------------------------------------------------
    if wind_enabled and WIND_COMPENSATION:
        alpha_d = clamp(dt / WIND_DERIV_TAU, 0.0, 1.0)

        dex_limited = clamp(dex, -WIND_DERIV_LIMIT, WIND_DERIV_LIMIT)
        dey_limited = clamp(dey, -WIND_DERIV_LIMIT, WIND_DERIV_LIMIT)

        wind_dex_filt += alpha_d * (dex_limited - wind_dex_filt)
        wind_dey_filt += alpha_d * (dey_limited - wind_dey_filt)

        wind_ex_filt += alpha_d * (ex - wind_ex_filt)
        wind_ey_filt += alpha_d * (ey - wind_ey_filt)

        time_since_target = 0.0
        if measurement_start_time is not None:
            time_since_target = t_log[-1] - measurement_start_time

        pos_err_xy = np.sqrt(ex ** 2 + ey ** 2)

        # Learn the bias only after the main movement is mostly complete.
        # This avoids treating normal waypoint tracking motion as wind.
        if time_since_target > WIND_LEARN_AFTER and pos_err_xy < WIND_LEARN_RADIUS:
            wind_bias_x += WIND_BIAS_KI_XY * wind_ex_filt * dt
            wind_bias_y += WIND_BIAS_KI_XY * wind_ey_filt * dt
            wind_bias_x = clamp(wind_bias_x, -WIND_BIAS_LIMIT, WIND_BIAS_LIMIT)
            wind_bias_y = clamp(wind_bias_y, -WIND_BIAS_LIMIT, WIND_BIAS_LIMIT)
        else:
            wind_bias_x *= WIND_LEAK
            wind_bias_y *= WIND_LEAK

        vref_x += (
            WIND_EXTRA_KP_XY * ex
            + WIND_EXTRA_KD_XY * wind_dex_filt
            + wind_bias_x
        )
        vref_y += (
            WIND_EXTRA_KP_XY * ey
            + WIND_EXTRA_KD_XY * wind_dey_filt
            + wind_bias_y
        )

        vref_x = clamp(vref_x, -WIND_VREF_LIMIT_XY, WIND_VREF_LIMIT_XY)
        vref_y = clamp(vref_y, -WIND_VREF_LIMIT_XY, WIND_VREF_LIMIT_XY)

    ex_prev = ex
    ey_prev = ey
    ez_prev = ez

    vref_x_log.append(vref_x)
    vref_y_log.append(vref_y)
    vref_z_log.append(vref_z)

    # --------------------------------------------------------
    # Inner loop: velocity PID.
    # Tracks the desired velocity from the outer loop.
    # --------------------------------------------------------
    evx = vref_x - vx_meas
    evy = vref_y - vy_meas
    evz = vref_z - vz_meas

    devx = (evx - evx_prev) / dt if dt > 0 else 0.0
    devy = (evy - evy_prev) / dt if dt > 0 else 0.0
    devz = (evz - evz_prev) / dt if dt > 0 else 0.0

    ix_vel += evx * dt
    iy_vel += evy * dt
    iz_vel += evz * dt

    vx_world = Kp_vel * evx + Ki_vel * ix_vel + Kd_vel * devx
    vy_world = Kp_vel * evy + Ki_vel * iy_vel + Kd_vel * devy
    vz_cmd = Kp_z_vel * evz + Ki_z_vel * iz_vel + Kd_z_vel * devz

    evx_prev = evx
    evy_prev = evy
    evz_prev = evz

    # --------------------------------------------------------
    # Yaw PID.
    # The yaw error is wrapped to [-pi, pi] to avoid long rotations.
    # --------------------------------------------------------
    eyaw = wrap_to_pi(tyaw - yaw)
    deyaw = (eyaw - eyaw_prev) / dt if dt > 0 else 0.0
    iyaw += eyaw * dt

    rot_cmd = Kp_yaw * eyaw + Ki_yaw * iyaw + Kd_yaw * deyaw
    eyaw_prev = eyaw

    # --------------------------------------------------------
    # Axis transformation.
    # The position controller works in world coordinates, but the drone
    # command frame uses local forward/left directions. Rotate x/y velocity
    # command from world frame into local frame using current yaw.
    # --------------------------------------------------------
    R_world_to_local = np.array([
        [np.cos(yaw), np.sin(yaw)],
        [-np.sin(yaw), np.cos(yaw)]
    ])

    vx_local, vy_local = R_world_to_local @ np.array([vx_world, vy_world])

    # --------------------------------------------------------
    # Safety saturation.
    # Practical lab guidance: velocity and yaw-rate commands should remain
    # within [-100, 100].
    # --------------------------------------------------------
    vx_local = clamp(vx_local, -100, 100)
    vy_local = clamp(vy_local, -100, 100)
    vz_cmd = clamp(vz_cmd, -100, 100)
    rot_cmd = clamp(rot_cmd, -100, 100)

    # --------------------------------------------------------
    # Optional logging and performance calculation.
    # --------------------------------------------------------
    position_error = np.sqrt(ex ** 2 + ey ** 2 + ez ** 2)

    csv_initialized, csv_filename = log_to_csv(
        csv_initialized, csv_filename, run_id,
        t_log[-1], x, y, z, yaw,
        tx, ty, tz, tyaw,
        ex, ey, ez, eyaw,
        position_error,
        vx_meas, vy_meas, vz_meas, yaw_rate_est,
        vref_x, vref_y, vref_z,
        vx_local, vy_local, vz_cmd, rot_cmd
    )

    if measurement_active:
        elapsed = t_log[-1] - measurement_start_time

        # Same idea as the coursework marking window:
        # allow 10 seconds to reach the setpoint, then assess the next 10 seconds.
        if 10 <= elapsed <= 20:
            measurement_data.append((position_error, abs(eyaw)))

        if elapsed > 20 and len(measurement_data) > 0:
            compute_performance(measurement_data)
            measurement_active = False

    return float(vx_local), float(vy_local), float(vz_cmd), float(rot_cmd)
