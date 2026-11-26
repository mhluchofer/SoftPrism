#!/usr/bin/env python3
"""
Validación experimental inicial de SoftPrism.

Flujo:
1. Calcula la pose PCC objetivo.
2. Calcula las longitudes objetivo de los tendones.
3. Convierte las longitudes en posiciones angulares de motor.
4. Inicializa motores e IMU y registra el estado inicial.
5. Tras confirmación manual, envía una única consigna.
6. Registra lecturas de IMU y motores con marcas temporales.
7. Guarda los datos en CSV.

No ordena un retorno automático al finalizar.
"""

import csv
import time
from datetime import datetime
from pathlib import Path


import numpy as np

from softprism import (
    Geometry,
    Material,
    ActuationConfig,
    SoftPrism,
    TendonMotorBridge,
)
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
kinematics = Kinematics(robot)
bridge = TendonMotorBridge(robot, pulley_radius=0.0065)


# ============================================================
# 2. PARÁMETROS DE LA PRUEBA
# ============================================================

MOTOR_IDS = [1, 2, 3]
MOTOR_CONFIG = "SoftNeckMotorConfig.json"

VELOCITY = 12
ACCELERATION = 12

TARGET_INCLINATION_DEG = 12.0
TARGET_ORIENTATION_DEG = 210.0

N_SAMPLES = 400
SAMPLE_PERIOD_S = 0.001


# Directorio del propio script: examples/
EXAMPLES_DIR = Path(__file__).resolve().parent

# Directorio para los datos experimentales: examples/data/
CSV_DIR = EXAMPLES_DIR / "data"
CSV_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = CSV_DIR / (
    f"softprism_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
)



def read_imu(sensor):
    """Lee inclinación y orientación usando la interfaz actual del proyecto."""
    inclination, orientation = sensor.readSensorNeck(sensor)
    return float(inclination), float(orientation)


def print_kinematic_prediction(q):
    """Muestra la predicción geométrica PCC para la configuración objetivo."""
    theta, phi = map(float, q)

    tip = kinematics.tip_position(theta, phi)
    rotation = kinematics.rotation_matrix(theta, phi)
    transform = kinematics.homogeneous_transform(theta, phi)

    print("\n========== PREDICCIÓN CINEMÁTICA PCC ==========")
    print(
        f"q objetivo [theta, phi] = "
        f"[{np.rad2deg(theta):.2f}, {np.rad2deg(phi):.2f}] deg"
    )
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
    motors_started = False

    try:
        # ----------------------------------------------------
        # 3. CALCULAR OBJETIVO PCC Y CONSIGNAS DE ACTUACIÓN
        # ----------------------------------------------------
        q_target = np.deg2rad(
            [TARGET_INCLINATION_DEG, TARGET_ORIENTATION_DEG]
        )

        print_kinematic_prediction(q_target)
        T_target = kinematics.homogeneous_transform(*q_target)

        # Ruta explícita: configuración -> longitudes -> ángulos de motor.
        lengths_target = np.asarray(
            robot.actuation.tendon_lengths(q_target), dtype=float
        )
        if lengths_target.shape != (3,):
            raise ValueError(
                "robot.actuation.tendon_lengths(q) debe devolver tres longitudes."
            )
        if not np.all(np.isfinite(lengths_target)):
            raise ValueError("Las longitudes calculadas contienen valores no finitos.")

        motor_target = np.asarray(
            bridge.motor_angles_from_lengths(lengths_target), dtype=float
        )
        if motor_target.shape != (3,):
            raise ValueError(
                "bridge.motor_angles_from_lengths() debe devolver tres ángulos."
            )
        if not np.all(np.isfinite(motor_target)):
            raise ValueError("Las consignas de motor contienen valores no finitos.")

        print("========== OBJETIVO DE ACTUACIÓN ==========")
        print("Longitudes objetivo de tendones [m]:",
              np.round(lengths_target, 6))
        print("Consignas objetivo de motor [rad]:",
              np.round(motor_target, 6))
        print("Consignas objetivo de motor [deg]:",
              np.round(np.rad2deg(motor_target), 2))
        print("===========================================\n")

        # ----------------------------------------------------
        # 4. INICIALIZAR MOTORES Y LEER ESTADO INICIAL
        # ----------------------------------------------------
        print("Inicializando motores...")
        motors.loadMotors(MOTOR_IDS, MOTOR_CONFIG)
        motors.startMotors()
        motors_started = True
        motors.setupPositionsMode(VELOCITY, ACCELERATION)
        time.sleep(0.5)

        motor_positions_initial = np.asarray(
            list(motors.getPositions()), dtype=float
        )
        print("Posiciones iniciales de motores [rad]:",
              np.round(motor_positions_initial, 6))

        # ----------------------------------------------------
        # 5. INICIALIZAR IMU Y LEER POSTURA INICIAL
        # ----------------------------------------------------
        print("\nIniciando lectura del IMU...")
        sensor.sensorStream()
        sensor_started = True
        time.sleep(1.0)

        inclination_initial, orientation_initial = read_imu(sensor)
        print(
            f"IMU inicial: inclinación={inclination_initial:.2f} deg, "
            f"orientación={orientation_initial:.2f} deg"
        )

        # ----------------------------------------------------
        # 6. CONFIRMACIÓN MANUAL
        # ----------------------------------------------------
        print("Objetivo físico que se enviará:")
        print(
            f"  inclinación = {TARGET_INCLINATION_DEG:.2f} deg\n"
            f"  orientación = {TARGET_ORIENTATION_DEG:.2f} deg"
        )
        confirmation = input(
            "\nComprueba que el cuello está despejado y que el movimiento "
            "es seguro. Escribe MOVER para enviar una única consigna: "
        ).strip()

        if confirmation != "MOVER":
            print("Prueba cancelada: no se ha enviado ninguna consigna.")
            return

        # ----------------------------------------------------
        # 7. ENVIAR UNA ÚNICA CONSIGNA
        # ----------------------------------------------------
        print(
            "\nEnviando una única consigna para "
            f"q=[{TARGET_INCLINATION_DEG:.2f} deg, "
            f"{TARGET_ORIENTATION_DEG:.2f} deg]..."
        )
        motors.setPositions(motor_target)

        # ----------------------------------------------------
        # 8. REGISTRAR RESPUESTA EXPERIMENTAL EN CSV
        # ----------------------------------------------------
        fieldnames = [
            "sample",
            "elapsed_s",
            "imu_inclination_deg",
            "imu_orientation_deg",
            "motor_1_rad",
            "motor_2_rad",
            "motor_3_rad",
        ]

        print("\nRegistrando respuesta experimental...")
        print(f"CSV: {CSV_PATH}")
        print(
            "Muestra | tiempo [s] | inclinación IMU [deg] | "
            "orientación IMU [deg] | motores [rad]"
        )

        start_time = time.monotonic()
        next_sample_time = start_time

        with CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()

            for i in range(N_SAMPLES):
                next_sample_time += SAMPLE_PERIOD_S
                delay = next_sample_time - time.monotonic()
                if delay > 0:
                    time.sleep(delay)

                elapsed = time.monotonic() - start_time
                inclination, orientation = read_imu(sensor)
                motor_positions = np.asarray(
                    list(motors.getPositions()), dtype=float
                )

                if motor_positions.shape != (3,):
                    raise ValueError(
                        "getPositions() no devolvió exactamente tres posiciones."
                    )

                writer.writerow({
                    "sample": i + 1,
                    "elapsed_s": f"{elapsed:.6f}",
                    "imu_inclination_deg": f"{inclination:.6f}",
                    "imu_orientation_deg": f"{orientation:.6f}",
                    "motor_1_rad": f"{motor_positions[0]:.8f}",
                    "motor_2_rad": f"{motor_positions[1]:.8f}",
                    "motor_3_rad": f"{motor_positions[2]:.8f}",
                })

                print(
                    f"{i + 1:>7} | {elapsed:>10.3f} | "
                    f"{inclination:>21.2f} | {orientation:>22.2f} | "
                    f"{np.round(motor_positions, 5)}"
                )

        print("\nRegistro terminado.")
        print(f"Datos guardados en: {CSV_PATH}")
        print(
            "Se ha ordenado un retorno automático."
        )
        motors.setPositions([0, 0, 0])  # set motors to initial position

    finally:
        if sensor_started:
            print("\nLa lectura del IMU se ha iniciado durante esta prueba.")
        if motors_started:
            print(
                "Los motores se inicializaron durante esta prueba. Sigue el "
                "procedimiento seguro del controlador antes de desconectarlos "
                "o deshabilitarlos."
            )


if __name__ == "__main__":
    main()
