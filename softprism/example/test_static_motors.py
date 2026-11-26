import numpy as np
import time

from softprism import (
    Geometry,
    Material,
    ActuationConfig,
    SoftPrism,
    TendonMotorBridge,
)

from softprism.hardware.system_motors import SystemMotors
from softprism.hardware.sensor import Sensor


# ============================================================
# 1. SOFTPRISM MODEL
# ============================================================

geometry = Geometry(
    length=0.105,
    n_prisms=5,
    prism_side=0.07,
    prism_thickness=0.0145,
    backbone_radius=0.009
)

material = Material(
    backbone_mass=0.03,
    prism_mass=0.01,
    young_modulus=2e6
)

actuation_config = ActuationConfig(
    n_tendons=3,
    tendon_distance=0.03
)

robot = SoftPrism(
    geometry,
    material,
    actuation_config
)


# ============================================================
# 2. TENDON-MOTOR BRIDGE
# ============================================================

bridge = TendonMotorBridge(
    robot,
    pulley_radius=0.0065
)


# ============================================================
# 3. DESIRED STATIC CONFIGURATION
# ============================================================

theta_deg = 0.0
phi_deg = 0.0

theta = np.deg2rad(theta_deg)
phi = np.deg2rad(phi_deg)

q = np.array([theta, phi])


# ============================================================
# 4. CALCULATE TARGET MOTOR POSITIONS
# ============================================================

tendon_lengths = robot.actuation.tendon_lengths(q)
motor_angles = bridge.motor_angles_from_q(q)

print("\n======================================")
print(" SOFTPRISM OPEN-LOOP TEST")
print("======================================")

print(f"Desired theta = {theta_deg:.3f} deg")
print(f"Desired phi   = {phi_deg:.3f} deg")

print("\nDesired tendon lengths:")

for i, length in enumerate(tendon_lengths):
    print(f"  Tendon {i+1}: {length*1000:.3f} mm")

print("\nTarget motor angles:")

for i, angle in enumerate(motor_angles):
    print(f"  Motor {i+1}: {angle:.6f} rad "
          f"({np.rad2deg(angle):.3f} deg)")


# ============================================================
# 5. INITIALIZE IMU SENSOR
# ============================================================

mi_sensor = Sensor()
mi_sensor.sensorStream()
time.sleep(5)  # Allow time for the sensor to initialize

print("\nIMU sensor initialized.")


# ============================================================
# 6. INITIALIZE MOTORS
# ============================================================

motors = SystemMotors(3)

motors.loadMotors([1, 2, 3],"SoftNeckMotorConfig.json")  # Load motor IDs and configuration

print("\nCurrent motor positions:")

current_positions = list(motors.getPositions())

for i, position in enumerate(current_positions):
    print(f"  Motor {i+1}: {position}")


# ============================================================
# 7. START MOTORS AND CONFIGURE POSITION MODE
# ============================================================

print("\nStarting motors...")

motors.startMotors()

YOUR_VELOCITY = 6
YOUR_ACCELERATION = 6

motors.setupPositionsMode(YOUR_VELOCITY,YOUR_ACCELERATION)


# ============================================================
# 8. READ INITIAL IMU MEASUREMENT
# ============================================================

print("\nInitial IMU measurement:")

inclination_initial, orientation_initial = (
    mi_sensor.readSensorNeck(mi_sensor)
)

print(f"  Inclination: {float(inclination_initial):.2f} deg")
print(f"  Orientation (raw): {float(orientation_initial):.2f} deg")


# ============================================================
# 9. SEND STATIC POSITION ONCE
# ============================================================

print("\nSending target motor positions...")

motors.setPositions(motor_angles)


print("Target positions sent.")

for i in np.arange(0, 700, 0.02):
    inclination, orientation = mi_sensor.readSensorNeck(mi_sensor)  # new method of teh sensor class

    print("Inclination: ", round(inclination, 1),
          " Orientation: ", round(orientation, 1))


# Allow time for the mechanism to move
time.sleep(0.5)


# ============================================================
# 10. READ FINAL MOTOR POSITIONS AND IMU
# ============================================================

final_positions = list(motors.getPositions())

inclination_final, orientation_final = (
    mi_sensor.readSensorNeck(mi_sensor)
)

print("\n======================================")
print(" FINAL MEASUREMENTS")
print("======================================")

print("\nFinal motor positions:")

for i, position in enumerate(final_positions):
    print(f"  Motor {i+1}: {position}")

print("\nFinal IMU measurements:")

print(f"  Inclination: {float(inclination_final):.2f} deg")
print(f"  Orientation (raw): {float(orientation_final):.2f} deg")


# ============================================================
# 11. END
# ============================================================

# Uncomment only if you have verified that this is the
# appropriate stopping procedure for your motor hardware.
# motors.stopMotors()

print("\nOpen-loop test completed.")