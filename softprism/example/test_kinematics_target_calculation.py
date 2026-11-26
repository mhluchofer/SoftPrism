import numpy as np

from softprism import (
    Geometry,
    Material,
    ActuationConfig,
    SoftPrism,
    TendonMotorBridge,
)
from softprism.kinematics import Kinematics


# ============================================================
# 1. SOFTPRISM MODEL
# ============================================================

geometry = Geometry(
    length=0.105,
    n_prisms=5,
    prism_side=0.07,
    prism_thickness=0.0145,
    backbone_radius=0.009,
)

material = Material(
    backbone_mass=0.03,
    prism_mass=0.01,
    young_modulus=2e6,
)

actuation_config = ActuationConfig(
    n_tendons=3,
    tendon_distance=0.03,
)

robot = SoftPrism(
    geometry,
    material,
    actuation_config,
)


# ============================================================
# 2. KINEMATICS AND TENDON-MOTOR BRIDGE
# ============================================================

kinematics = Kinematics(robot)

bridge = TendonMotorBridge(
    robot,
    pulley_radius=0.0065,
)


# ============================================================
# 3. ARTICULAR CONFIGURATIONS
# ============================================================

# q = [theta, phi], in radians.
# Initial configuration: straight neck.
q_initial = np.array([
    np.deg2rad(0.0),
    np.deg2rad(0.0),
])

# Test target: 10 degrees of inclination, phi = 0 degrees.
# This is only a calculation; it does not command the hardware.
q_target = np.array([
    np.deg2rad(10.0),
    np.deg2rad(0.0),
])


def print_vector(label, values, units=""):
    values = np.asarray(values, dtype=float).reshape(-1)
    formatted = ", ".join(f"{value:+.8f}" for value in values)
    print(f"{label}: [{formatted}]{(' ' + units) if units else ''}")


def describe_configuration(label, q):
    theta, phi = q

    print(f"\n--- {label} ---")
    print_vector("q [theta, phi]", q, "rad")
    print_vector("q [theta, phi]", np.rad2deg(q), "deg")

    # Theoretical kinematic quantities.
    tip_position = kinematics.tip_position(theta, phi)
    rotation = kinematics.rotation_matrix(theta, phi)
    transform = kinematics.homogeneous_transform(theta, phi)

    print_vector("Theoretical tip position [x, y, z]", tip_position, "m")
    print("Theoretical rotation matrix R:")
    print(np.array2string(rotation, precision=6, suppress_small=True))
    print("Homogeneous transformation T:")
    print(np.array2string(transform, precision=6, suppress_small=True))

    # Actuation mapping. These are target values only; no hardware is commanded.
    tendon_lengths = robot.actuation.tendon_lengths(q)
    motor_angles = bridge.motor_angles_from_q(q)

    print_vector("Tendon lengths", tendon_lengths, "m")
    print_vector("Motor target angles", motor_angles, "rad")
    print_vector("Motor target angles", np.rad2deg(motor_angles), "deg")


def main():
    print("\n================================================")
    print(" SOFTPRISM - KINEMATIC TARGET CALCULATION ONLY")
    print(" NO MOTORS ARE INITIALIZED OR MOVED")
    print("================================================")

    describe_configuration("INITIAL CONFIGURATION", q_initial)
    describe_configuration("TARGET CONFIGURATION", q_target)

    print("\n================================================")
    print(" CALCULATION COMPLETED")
    print(" No SystemMotors or Sensor objects were created.")
    print(" No movement commands were sent to the hardware.")
    print("================================================")


if __name__ == "__main__":
    main()
