#!/usr/bin/env python3
"""
Comprobación cinemática inicial de SoftPrism.

1. Calcula la pose teórica con Kinematics (modelo PCC).
2. Calcula las consignas de los motores con TendonMotorBridge.
3. Inicializa motores e IMU y muestra las lecturas iniciales.
4. Tras confirmación manual, envía una sola consigna q=[10 deg, 0 deg].
5. Mantiene la consigna y registra diez lecturas del IMU y de los motores.

No ejecuta un retorno automático a la posición inicial.
"""

import time
import numpy as np

from softprism import Geometry, Material, ActuationConfig, SoftPrism, TendonMotorBridge
from softprism.kinematics import Kinematics
from softprism.hardware.system_motors import SystemMotors
from softprism.hardware.sensor import Sensor


# ============================================================
# 1. MODELO SOFTPRISM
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

robot = SoftPrism(geometry, material, actuation_config)

# Modelo cinemático PCC y puente entre coordenadas del modelo y motores.
kinematics = Kinematics(robot)
bridge = TendonMotorBridge(robot, pulley_radius=0.0065)


# ============================================================
# 2. PARÁMETROS DE LA PRUEBA
# ============================================================

MOTOR_IDS = [1, 2, 3]
MOTOR_CONFIG = "SoftNeckMotorConfig.json"
VELOCITY = 12
ACCELERATION = 12

TARGET_INCLINATION_DEG = 30.0
TARGET_ORIENTATION_DEG =180.0
N_IMU_READS = 500
SAMPLE_PERIOD_S = 0.005


def read_imu(sensor):
    """Devuelve inclinación y orientación según la interfaz del proyecto."""
    inclination, orientation = sensor.readSensorNeck(sensor)
    return float(inclination), float(orientation)


def print_kinematic_prediction(q):
    """Imprime la predicción geométrica calculada por Kinematics."""
    theta, phi = float(q[0]), float(q[1])

    tip = kinematics.tip_position(theta, phi)
    rotation = kinematics.rotation_matrix(theta, phi)
    transform = kinematics.homogeneous_transform(theta, phi)

    print("\n========== PREDICCIÓN CINEMÁTICA PCC ==========")
    print(f"q = [theta, phi] = [{np.rad2deg(theta):.2f}, "
          f"{np.rad2deg(phi):.2f}] deg")
    print("Posición teórica del extremo [m] (x, y, z):")
    print(np.array2string(tip, precision=8, suppress_small=True))
    print("Matriz de rotación teórica R:")
    print(np.array2string(rotation, precision=6, suppress_small=True))
    print("Transformación homogénea T:")
    print(np.array2string(transform, precision=6, suppress_small=True))
    print("===============================================\n")


def main():
    motors = SystemMotors(3)
    sensor = Sensor()
    sensor_started = False

    try:
        # ----------------------------------------------------
        # 3. CALCULAR LA PREDICCIÓN ANTES DE MOVER EL CUELLO
        # ----------------------------------------------------
        q_target = np.deg2rad([
            TARGET_INCLINATION_DEG,
            TARGET_ORIENTATION_DEG,
        ])

        print_kinematic_prediction(q_target)

        # Consigna de actuadores: conversión q -> posiciones de motor.
        motor_target = np.asarray(
            bridge.motor_angles_from_q(q_target), dtype=float
        )

        print("========== CONSIGNA DE ACTUADORES ==========")
        print("Posiciones objetivo de motor [rad]:",
              np.round(motor_target, 6))
        print("Posiciones objetivo de motor [deg]:",
              np.round(np.rad2deg(motor_target), 2))
        print("============================================\n")

        # ----------------------------------------------------
        # 4. INICIALIZAR MOTORES Y LEER POSICIONES INICIALES
        # ----------------------------------------------------
        print("Inicializando motores...")
        motors.loadMotors(MOTOR_IDS, MOTOR_CONFIG)
        motors.startMotors()
        motors.setupPositionsMode(VELOCITY, ACCELERATION)
        time.sleep(0.5)

        motor_positions_initial = np.asarray(
            list(motors.getPositions()), dtype=float
        )
        print("Posiciones iniciales de los motores [rad]:",
              np.round(motor_positions_initial, 6))

        # ----------------------------------------------------
        # 5. INICIALIZAR IMU Y LEER POSTURA INICIAL
        # ----------------------------------------------------
        print("\nIniciando lectura del IMU...")
        sensor.sensorStream()
        sensor_started = True
        time.sleep(1.0)

        inclination_initial, orientation_initial = read_imu(sensor)
        print(f"IMU inicial: inclinación={inclination_initial:.2f} deg, "
              f"orientación={orientation_initial:.2f} deg")

        # ----------------------------------------------------
        # 6. CONFIRMACIÓN ANTES DEL MOVIMIENTO
        # ----------------------------------------------------
        confirmation = input(
            "\nComprueba que el cuello está despejado y que el movimiento "
            "es seguro. Escribe MOVER para enviar una única consigna: "
        ).strip()

        if confirmation != "MOVER":
            print("Prueba cancelada: no se ha enviado ninguna consigna.")
            return

        # ----------------------------------------------------
        # 7. ENVIAR UNA ÚNICA CONSIGNA DE POSICIÓN
        # ----------------------------------------------------
        print("\nEnviando una única consigna para q=[10 deg, 0 deg]...")
        motors.setPositions(motor_target)

        # ----------------------------------------------------
        # 8. MANTENER LA CONSIGNA Y REGISTRAR RESPUESTA FÍSICA
        # ----------------------------------------------------
        print("\nLecturas durante el mantenimiento de la consigna.")
        print("Muestra | inclinación IMU [deg] | orientación IMU [deg] | motores [rad]")

        for i in range(N_IMU_READS):
            time.sleep(SAMPLE_PERIOD_S)
            inclination, orientation = read_imu(sensor)
            motor_positions = np.asarray(
                list(motors.getPositions()), dtype=float
            )

            print(
                f"{i + 1:>7} | "
                f"{inclination:>21.2f} | "
                f"{orientation:>20.2f} | "
                f"{np.round(motor_positions, 5)}"
            )

        print("\nComprobación finalizada. Se ha ordenado el retorno "
              "automático a la posición inicial.")
        motors.setPositions([0, 0, 0])  # set motors to initial position

    finally:
        if sensor_started:
            print("\nFin de la lectura del IMU.")
        print("Sigue el procedimiento seguro de tu controlador antes de "
              "desconectar o deshabilitar los motores.")


if __name__ == "__main__":
    main()