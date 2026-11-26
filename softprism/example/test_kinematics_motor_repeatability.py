import time
import numpy as np

from softprism import (
    Geometry, Material, ActuationConfig, SoftPrism, TendonMotorBridge,
)
from softprism.hardware.system_motors import SystemMotors


# 1. SOFTPRISM MODEL
geometry = Geometry(
    length=0.105, n_prisms=5, prism_side=0.07,
    prism_thickness=0.0145, backbone_radius=0.009,
)
material = Material(
    backbone_mass=0.03, prism_mass=0.01, young_modulus=2e6,
)
actuation_config = ActuationConfig(n_tendons=3, tendon_distance=0.03)
robot = SoftPrism(geometry, material, actuation_config)


# 2. TENDON-MOTOR BRIDGE
bridge = TendonMotorBridge(robot, pulley_radius=0.0065)


# 3. TEST CONFIGURATION
MOTOR_IDS = [1, 2, 3]
N_MOTORS = len(MOTOR_IDS)
MOTOR_CONFIG = "SoftNeckMotorConfig.json"
VELOCITY = 6
ACCELERATION = 6

# Small test displacement. Verify that it is safe for the actual mechanism.
STEP_RAD = 0.01
SETTLE_TIME_S = 1.0


def read_positions(motors):
    """Convert getPositions() generator to a validated array."""
    positions = np.asarray(list(motors.getPositions()), dtype=float).reshape(-1)
    if positions.size != N_MOTORS:
        raise RuntimeError(
            f"Se esperaban {N_MOTORS} posiciones, pero se recibieron "
            f"{positions.size}: {positions}"
        )
    if not np.all(np.isfinite(positions)):
        raise RuntimeError(f"Posiciones no válidas: {positions}")
    return positions


def print_positions(label, positions):
    print(f"\n{label}")
    for motor_id, position in zip(MOTOR_IDS, positions):
        print(f"  Motor {motor_id}: {position:+.6f} rad")


def wait_and_read(motors):
    time.sleep(SETTLE_TIME_S)
    return read_positions(motors)


def main():
    print("\n==========================================")
    print(" SOFTPRISM - SINGLE-MOVEMENT REPEATABILITY")
    print("==========================================")
    print(f"Motor IDs: {MOTOR_IDS}")
    print(f"Test displacement: {STEP_RAD:.4f} rad")
    print(f"Settle time: {SETTLE_TIME_S:.1f} s")

    motors = SystemMotors(N_MOTORS)
    reference = None

    try:
        print("\nLoading motors...")
        motors.loadMotors(MOTOR_IDS, MOTOR_CONFIG)

        print("\nStarting motors...")
        motors.startMotors()

        print("\nConfiguring position mode...")
        motors.setupPositionsMode(VELOCITY, ACCELERATION)
        time.sleep(0.5)

        reference = read_positions(motors)
        print_positions("Reference positions [rad]:", reference)

        print(
            "\nThe test will move one motor at a time by +"
            f"{STEP_RAD:.4f} rad, then command all motors back to the "
            "measured reference."
        )
        print("Check that the robot is clear of obstacles and the motion is safe.")
        if input("Type MOVE to execute the test: ").strip() != "MOVE":
            print("Test cancelled. No movement commands were sent.")
            return

        results = []

        for index, motor_id in enumerate(MOTOR_IDS):
            print(f"\n========== MOTOR {motor_id} ==========")

            target = reference.copy()
            target[index] += STEP_RAD

            print_positions("Commanded target [rad]:", target)
            motors.setPositions(target)
            measured_out = wait_and_read(motors)
            print_positions("Measured positions after movement [rad]:", measured_out)

            print_positions("Commanding return to reference [rad]:", reference)
            motors.setPositions(reference)
            measured_return = wait_and_read(motors)
            print_positions("Measured positions after return [rad]:", measured_return)

            errors = measured_return - reference
            tested_motor_error = errors[index]
            results.append((motor_id, STEP_RAD, tested_motor_error))

            print("\nReturn error relative to reference:")
            for other_id, error in zip(MOTOR_IDS, errors):
                print(f"  Motor {other_id}: {error:+.6f} rad")

            print(
                f"Motor {motor_id} return error: {tested_motor_error:+.6f} rad "
                f"({np.rad2deg(tested_motor_error):+.4f} deg)"
            )

        print("\n==========================================")
        print(" SUMMARY")
        print("==========================================")
        for motor_id, commanded_step, error in results:
            print(
                f"Motor {motor_id}: step = {commanded_step:.4f} rad; "
                f"return error = {error:+.6f} rad "
                f"({np.rad2deg(error):+.4f} deg)"
            )
        print(
            "\nNote: one return measurement per motor is a preliminary check, "
            "not a statistical repeatability characterization."
        )

    finally:
        # Best-effort return to the initial measured reference.
        # This does not replace the hardware's verified emergency-stop procedure.
        if reference is not None:
            try:
                print("\nAttempting final return to the initial reference...")
                motors.setPositions(reference)
                time.sleep(SETTLE_TIME_S)
                print_positions(
                    "Positions after final return attempt [rad]:",
                    read_positions(motors),
                )
            except Exception as exc:
                print(f"WARNING: final return command/read failed: {exc}")

        # stopMotors() is intentionally not called until its behavior is verified.
        print(
            "\nEnd of test. Verify the robot's physical state and use the "
            "hardware's verified shutdown procedure."
        )


if __name__ == "__main__":
    main()