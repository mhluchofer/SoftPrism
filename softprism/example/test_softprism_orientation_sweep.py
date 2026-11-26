#!/usr/bin/env python3
"""Barrido experimental de orientaciones de SoftPrism con inclinación fija.

Para cada orientación objetivo:
1. Calcula la pose PCC, las longitudes de tendón y las consignas de motor.
2. Envía la consigna tras una única confirmación manual.
3. Espera el tiempo de estabilización configurado.
4. Registra lecturas de IMU y posiciones de motor en un CSV común.

El barrido pasa directamente de una orientación a la siguiente. No ordena
un retorno automático al finalizar; comprueba la postura física y aplica el
procedimiento seguro del laboratorio.
"""

import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from softprism import Geometry, Material, ActuationConfig, SoftPrism, TendonMotorBridge
from softprism.kinematics import Kinematics
from softprism.hardware.system_motors import SystemMotors
from softprism.hardware.sensor import Sensor


# ============================================================
# 1. MODELO SOFTPRISM (conservado del script base)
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
# 2. PARÁMETROS DE LA PRUEBA 1: BARRIDO DE ORIENTACIÓN
# ============================================================
MOTOR_IDS = [1, 2, 3]
MOTOR_CONFIG = "SoftNeckMotorConfig.json"

VELOCITY = 12
ACCELERATION = 12

TARGET_INCLINATION_DEG = 12.0
TARGET_ORIENTATIONS_DEG = [0.0, 90.0, 180.0, 270.0]

N_SAMPLES = 400
SAMPLE_PERIOD_S = 0.001  # periodo solicitado; el real depende del hardware/lecturas
SETTLE_TIME_S = 1.0       # espera tras cada consigna antes de registrar

EXAMPLES_DIR = Path(__file__).resolve().parent
CSV_DIR = EXAMPLES_DIR / "data"
CSV_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = CSV_DIR / (
    f"softprism_orientation_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
)


def read_imu(sensor):
    """Lee inclinación y orientación usando la interfaz actual del proyecto."""
    inclination, orientation = sensor.readSensorNeck(sensor)
    return float(inclination), float(orientation)


def calculate_motor_target(inclination_deg, orientation_deg):
    """Convierte una configuración PCC [inclinación, orientación] en consignas."""
    q = np.deg2rad([inclination_deg, orientation_deg])
    transform = kinematics.homogeneous_transform(*q)
    lengths = np.asarray(robot.actuation.tendon_lengths(q), dtype=float)

    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)):
        raise ValueError(
            f"Longitudes de tendón inválidas para orientación {orientation_deg} deg: {lengths}"
        )

    motor_target = np.asarray(bridge.motor_angles_from_lengths(lengths), dtype=float)
    if motor_target.shape != (3,) or not np.all(np.isfinite(motor_target)):
        raise ValueError(
            f"Consignas de motor inválidas para orientación {orientation_deg} deg: {motor_target}"
        )

    return q, transform, lengths, motor_target


def print_target(orientation_deg, lengths, motor_target, transform):
    print("\n========== CONFIGURACIÓN OBJETIVO ==========")
    print(f"Inclinación objetivo: {TARGET_INCLINATION_DEG:.2f} deg")
    print(f"Orientación objetivo: {orientation_deg:.2f} deg")
    print("Longitudes objetivo de tendones [m]:", np.round(lengths, 6))
    print("Consignas de motor [rad]:", np.round(motor_target, 6))
    print("Consignas de motor [deg]:", np.round(np.rad2deg(motor_target), 2))
    print("Transformación homogénea PCC objetivo:")
    print(np.array2string(transform, precision=5, suppress_small=True))
    print("============================================")


def main():
    motors = SystemMotors(3)
    sensor = Sensor()
    sensor_started = False
    motors_started = False

    try:
        print("Prueba 1: barrido directo de orientaciones con inclinación fija.")
        print(f"Inclinación: {TARGET_INCLINATION_DEG:.1f} deg")
        print(f"Secuencia: {TARGET_ORIENTATIONS_DEG} deg")
        print(f"Muestras por orientación: {N_SAMPLES}")
        print(f"CSV de salida: {CSV_PATH}")

        # Inicializar motores y leer estado inicial.
        print("\nInicializando motores...")
        motors.loadMotors(MOTOR_IDS, MOTOR_CONFIG)
        motors.startMotors()
        motors_started = True
        motors.setupPositionsMode(VELOCITY, ACCELERATION)
        time.sleep(0.5)

        motor_positions_initial = np.asarray(list(motors.getPositions()), dtype=float)
        print("Posiciones iniciales de motores [rad]:", np.round(motor_positions_initial, 6))

        # Inicializar IMU y leer estado inicial.
        print("\nIniciando lectura del IMU...")
        sensor.sensorStream()
        sensor_started = True
        time.sleep(1.0)
        inclination_initial, orientation_initial = read_imu(sensor)
        print(
            f"IMU inicial: inclinación={inclination_initial:.2f} deg, "
            f"orientación={orientation_initial:.2f} deg"
        )

        # Calcular e imprimir todas las consignas antes de mover el hardware.
        targets = []
        for orientation_deg in TARGET_ORIENTATIONS_DEG:
            q, transform, lengths, motor_target = calculate_motor_target(
                TARGET_INCLINATION_DEG, orientation_deg
            )
            print_target(orientation_deg, lengths, motor_target, transform)
            targets.append((orientation_deg, q, lengths, motor_target))

        confirmation = input(
            "\nComprueba que el cuello está despejado y que toda la secuencia "
            "es segura. El robot pasará directamente entre orientaciones y "
            "no volverá a una referencia entre ellas. Escribe BARRER para iniciar: "
        ).strip()
        if confirmation != "BARRER":
            print("Prueba cancelada: no se ha enviado ninguna consigna.")
            return

        fieldnames = [
            "orientation_index",
            "target_inclination_deg",
            "target_orientation_deg",
            "sample",
            "elapsed_since_command_s",
            "elapsed_total_s",
            "imu_inclination_deg",
            "imu_orientation_deg",
            "motor_1_rad",
            "motor_2_rad",
            "motor_3_rad",
        ]

        total_start = time.monotonic()
        with CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()

            for orientation_index, (orientation_deg, q, lengths, motor_target) in enumerate(targets, start=1):
                print(
                    f"\n[{orientation_index}/{len(targets)}] Enviando consigna: "
                    f"inclinación={TARGET_INCLINATION_DEG:.1f} deg, "
                    f"orientación={orientation_deg:.1f} deg"
                )
                motors.setPositions(motor_target)
                command_time = time.monotonic()

                print(f"Esperando estabilización: {SETTLE_TIME_S:.2f} s...")
                time.sleep(SETTLE_TIME_S)

                print("Muestra | t desde consigna [s] | inclinación IMU | orientación IMU | motores [rad]")
                next_sample_time = time.monotonic()

                for sample in range(1, N_SAMPLES + 1):
                    next_sample_time += SAMPLE_PERIOD_S
                    delay = next_sample_time - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)

                    elapsed_since_command = time.monotonic() - command_time
                    elapsed_total = time.monotonic() - total_start
                    inclination, orientation = read_imu(sensor)
                    motor_positions = np.asarray(list(motors.getPositions()), dtype=float)
                    if motor_positions.shape != (3,) or not np.all(np.isfinite(motor_positions)):
                        raise ValueError("getPositions() no devolvió tres posiciones finitas.")

                    writer.writerow({
                        "orientation_index": orientation_index,
                        "target_inclination_deg": f"{TARGET_INCLINATION_DEG:.6f}",
                        "target_orientation_deg": f"{orientation_deg:.6f}",
                        "sample": sample,
                        "elapsed_since_command_s": f"{elapsed_since_command:.6f}",
                        "elapsed_total_s": f"{elapsed_total:.6f}",
                        "imu_inclination_deg": f"{inclination:.6f}",
                        "imu_orientation_deg": f"{orientation:.6f}",
                        "motor_1_rad": f"{motor_positions[0]:.8f}",
                        "motor_2_rad": f"{motor_positions[1]:.8f}",
                        "motor_3_rad": f"{motor_positions[2]:.8f}",
                    })

                    print(
                        f"{sample:>7} | {elapsed_since_command:>20.3f} | "
                        f"{inclination:>14.2f} | {orientation:>15.2f} | "
                        f"{np.round(motor_positions, 5)}"
                    )

                csv_file.flush()
                print(f"Registro de orientación {orientation_deg:.1f} deg completado.")

        print("\nBarrido finalizado.")
        print(f"Datos guardados en: {CSV_PATH}")
        print("No se ha ordenado un retorno automático a [0, 0, 0].")
        print("Comprueba la postura final y sigue el procedimiento seguro del laboratorio.")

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
