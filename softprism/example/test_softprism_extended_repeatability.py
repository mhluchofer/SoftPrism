#!/usr/bin/env python3
"""
Fase 4: repetibilidad de las configuraciones del barrido ampliado SoftPrism.

Basado en test_softprism_repeatability.py.

Matriz experimental:
- Inclinaciones objetivo: 10°, 20°, 30° y 40°.
- Orientaciones objetivo por inclinación: 0°, 45°, 90°, 135°, 180°, 225°, 270° y 315°.
- 5 repeticiones por configuración (32 configuraciones, 160 ensayos).
- 400 muestras por ensayo.

Secuencia de cada repetición:
referencia de motores -> objetivo -> estabilización -> adquisición -> referencia.

La referencia se captura a partir de las posiciones iniciales de los motores;
no implica necesariamente una postura recta. Debe comprobarse físicamente.
No se ordena un retorno automático al finalizar el programa.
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
# 1. MODELO SOFTPRISM (conservado de los scripts anteriores)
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
# 2. PARÁMETROS DE LA FASE 4
# ============================================================

MOTOR_IDS = [1, 2, 3]
MOTOR_CONFIG = "SoftNeckMotorConfig.json"

VELOCITY = 12
ACCELERATION = 12

TARGET_INCLINATIONS_DEG = [10.0, 20.0, 30.0, 40.0]
TARGET_ORIENTATIONS_DEG = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

N_REPETITIONS = 5
N_SAMPLES = 400
SAMPLE_PERIOD_S = 0.001
SETTLING_TIME_S = 1.0
REFERENCE_SETTLING_TIME_S = 1.0

EXAMPLES_DIR = Path(__file__).resolve().parent
CSV_DIR = EXAMPLES_DIR / "data"
CSV_DIR.mkdir(parents=True, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RAW_CSV_PATH = CSV_DIR / f"softprism_extended_repeatability_raw_{TIMESTAMP}.csv"
SUMMARY_CSV_PATH = CSV_DIR / f"softprism_extended_repeatability_summary_{TIMESTAMP}.csv"


def read_imu(sensor):
    """Lee inclinación y orientación con la interfaz actual del proyecto."""
    inclination, orientation = sensor.readSensorNeck(sensor)
    return float(inclination), float(orientation)


def wrap_angle_deg(angle_deg):
    """Normaliza una diferencia angular al intervalo [-180, 180)."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def circular_mean_deg(values_deg):
    """Media circular en grados."""
    values = np.deg2rad(np.asarray(values_deg, dtype=float))
    sine_mean = np.mean(np.sin(values))
    cosine_mean = np.mean(np.cos(values))
    if np.hypot(sine_mean, cosine_mean) < 1e-12:
        return float("nan")
    return float(np.rad2deg(np.arctan2(sine_mean, cosine_mean)) % 360.0)


def circular_std_deg(values_deg):
    """Desviación estándar circular aproximada en grados."""
    values = np.deg2rad(np.asarray(values_deg, dtype=float))
    sine_mean = np.mean(np.sin(values))
    cosine_mean = np.mean(np.cos(values))
    resultant_length = np.hypot(sine_mean, cosine_mean)
    if resultant_length <= 0.0:
        return float("nan")
    return float(np.rad2deg(np.sqrt(max(0.0, -2.0 * np.log(resultant_length)))))


def calculate_motor_target(inclination_deg, orientation_deg):
    """Convierte la configuración PCC en longitudes y consignas de motor."""
    q_target = np.deg2rad([inclination_deg, orientation_deg])
    lengths = np.asarray(robot.actuation.tendon_lengths(q_target), dtype=float)

    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)):
        raise ValueError(
            f"Longitudes no válidas para inclinación={inclination_deg}°, "
            f"orientación={orientation_deg}°."
        )

    motor_target = np.asarray(bridge.motor_angles_from_lengths(lengths), dtype=float)
    if motor_target.shape != (3,) or not np.all(np.isfinite(motor_target)):
        raise ValueError(
            f"Consignas de motor no válidas para inclinación={inclination_deg}°, "
            f"orientación={orientation_deg}°."
        )

    return q_target, lengths, motor_target


def collect_samples(sensor, motors, inclination_target_deg, orientation_target_deg, repetition, writer):
    """Registra muestras de IMU y motores durante una repetición."""
    start_time = time.monotonic()
    next_sample_time = start_time
    inclination_values = []
    orientation_values = []

    for sample_idx in range(N_SAMPLES):
        next_sample_time += SAMPLE_PERIOD_S
        delay = next_sample_time - time.monotonic()
        if delay > 0:
            time.sleep(delay)

        elapsed = time.monotonic() - start_time
        inclination, orientation = read_imu(sensor)
        motor_positions = np.asarray(list(motors.getPositions()), dtype=float)

        if motor_positions.shape != (3,) or not np.all(np.isfinite(motor_positions)):
            raise ValueError("getPositions() no devolvió tres posiciones finitas.")

        inclination_values.append(inclination)
        orientation_values.append(orientation)

        writer.writerow({
            "inclination_target_deg": inclination_target_deg,
            "orientation_target_deg": orientation_target_deg,
            "repetition": repetition,
            "sample": sample_idx + 1,
            "elapsed_s": f"{elapsed:.6f}",
            "imu_inclination_deg": f"{inclination:.6f}",
            "imu_orientation_deg": f"{orientation:.6f}",
            "motor_1_rad": f"{motor_positions[0]:.8f}",
            "motor_2_rad": f"{motor_positions[1]:.8f}",
            "motor_3_rad": f"{motor_positions[2]:.8f}",
        })

    return np.asarray(inclination_values), np.asarray(orientation_values)


def main():
    motors = SystemMotors(3)
    sensor = Sensor()
    sensor_started = False
    motors_started = False

    try:
        # ----------------------------------------------------
        # 3. INICIALIZAR MOTORES E IMU
        # ----------------------------------------------------
        print("Inicializando motores...")
        motors.loadMotors(MOTOR_IDS, MOTOR_CONFIG)
        motors.startMotors()
        motors_started = True
        motors.setupPositionsMode(VELOCITY, ACCELERATION)
        time.sleep(0.5)

        reference_positions = np.asarray(list(motors.getPositions()), dtype=float)
        if reference_positions.shape != (3,) or not np.all(np.isfinite(reference_positions)):
            raise ValueError("No se pudieron leer tres posiciones iniciales válidas.")

        print("Referencia de motores capturada [rad]:", np.round(reference_positions, 6))

        print("\nIniciando lectura del IMU...")
        sensor.sensorStream()
        sensor_started = True
        time.sleep(1.0)

        inclination_initial, orientation_initial = read_imu(sensor)
        print(
            f"IMU inicial: inclinación={inclination_initial:.2f}°, "
            f"orientación={orientation_initial:.2f}°"
        )

        # ----------------------------------------------------
        # 4. PRECALCULAR TODAS LAS CONFIGURACIONES
        # ----------------------------------------------------
        targets = []
        print("\n========== CONSIGNAS DE LAS 32 CONFIGURACIONES ==========")

        for inclination_deg in TARGET_INCLINATIONS_DEG:
            for orientation_deg in TARGET_ORIENTATIONS_DEG:
                q_target, lengths, motor_target = calculate_motor_target(
                    inclination_deg, orientation_deg
                )
                print(
                    f"Objetivo: inclinación={inclination_deg:.1f}°, "
                    f"orientación={orientation_deg:.1f}°"
                )
                print("  Longitudes de tendón [m]:", np.round(lengths, 6))
                print("  Consignas de motor [rad]:", np.round(motor_target, 6))
                print("  Consignas de motor [deg]:", np.round(np.rad2deg(motor_target), 2))
                targets.append((inclination_deg, orientation_deg, q_target, motor_target))

        total_trials = len(targets) * N_REPETITIONS
        print(f"\nConfiguraciones: {len(targets)}")
        print(f"Repeticiones por configuración: {N_REPETITIONS}")
        print(f"Total de ensayos objetivo: {total_trials}")
        print(f"Muestras por ensayo: {N_SAMPLES}")
        print(f"Total previsto de muestras: {total_trials * N_SAMPLES}")
        print(
            "\nIMPORTANTE: la referencia es la posición de motor capturada al inicio. "
            "No garantiza que el cuello esté recto. Verifica físicamente que la "
            "referencia y todos los movimientos sean seguros."
        )

        confirmation = input(
            "Comprueba la postura de referencia y las consignas. "
            "Escribe REPETIR para comenzar la fase 4: "
        ).strip()

        if confirmation != "REPETIR":
            print("Prueba cancelada: no se ha enviado ninguna consigna objetivo.")
            return

        raw_fields = [
            "inclination_target_deg",
            "orientation_target_deg",
            "repetition",
            "sample",
            "elapsed_s",
            "imu_inclination_deg",
            "imu_orientation_deg",
            "motor_1_rad",
            "motor_2_rad",
            "motor_3_rad",
        ]
        summary_fields = [
            "inclination_target_deg",
            "orientation_target_deg",
            "repetition",
            "inclination_mean_deg",
            "inclination_std_within_trial_deg",
            "orientation_circular_mean_deg",
            "orientation_circular_std_within_trial_deg",
            "inclination_error_mean_deg",
            "orientation_error_circular_mean_deg",
        ]

        summary_rows = []

        # ----------------------------------------------------
        # 5. EJECUTAR REPETICIONES Y REGISTRAR DATOS CRUDOS
        # ----------------------------------------------------
        with RAW_CSV_PATH.open("w", newline="", encoding="utf-8") as raw_file:
            writer = csv.DictWriter(raw_file, fieldnames=raw_fields)
            writer.writeheader()

            for config_index, (inclination_target, orientation_target, q_target, motor_target) in enumerate(targets, start=1):
                for repetition in range(1, N_REPETITIONS + 1):
                    print(
                        f"\nConfiguración {config_index}/{len(targets)}: "
                        f"inclinación={inclination_target:.1f}°, "
                        f"orientación={orientation_target:.1f}° | "
                        f"repetición {repetition}/{N_REPETITIONS}"
                    )

                    print("  Volviendo a la referencia de motores...")
                    motors.setPositions(reference_positions)
                    time.sleep(REFERENCE_SETTLING_TIME_S)

                    print("  Enviando consigna objetivo...")
                    motors.setPositions(motor_target)
                    time.sleep(SETTLING_TIME_S)

                    inc, ori = collect_samples(
                        sensor,
                        motors,
                        inclination_target,
                        orientation_target,
                        repetition,
                        writer,
                    )
                    raw_file.flush()

                    inc_mean = float(np.mean(inc))
                    inc_std = float(np.std(inc, ddof=1)) if len(inc) > 1 else 0.0
                    ori_mean = circular_mean_deg(ori)
                    ori_std = circular_std_deg(ori)
                    inc_error = inc_mean - inclination_target
                    ori_error = wrap_angle_deg(ori_mean - orientation_target)

                    summary_rows.append({
                        "inclination_target_deg": inclination_target,
                        "orientation_target_deg": orientation_target,
                        "repetition": repetition,
                        "inclination_mean_deg": f"{inc_mean:.6f}",
                        "inclination_std_within_trial_deg": f"{inc_std:.6f}",
                        "orientation_circular_mean_deg": f"{ori_mean:.6f}",
                        "orientation_circular_std_within_trial_deg": f"{ori_std:.6f}",
                        "inclination_error_mean_deg": f"{inc_error:.6f}",
                        "orientation_error_circular_mean_deg": f"{ori_error:.6f}",
                    })

                    print(
                        f"  Media IMU: inclinación={inc_mean:.2f}° "
                        f"(error {inc_error:+.2f}°), orientación={ori_mean:.2f}° "
                        f"(error circular {ori_error:+.2f}°)"
                    )
                    print(
                        "  Variación durante adquisición: "
                        f"inc={inc_std:.3f}°, ori={ori_std:.3f}°"
                    )

                    print("  Retornando a la referencia de motores...")
                    motors.setPositions(reference_positions)
                    time.sleep(REFERENCE_SETTLING_TIME_S)

        # ----------------------------------------------------
        # 6. GUARDAR RESUMEN POR REPETICIÓN
        # ----------------------------------------------------
        with SUMMARY_CSV_PATH.open("w", newline="", encoding="utf-8") as summary_file:
            summary_writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
            summary_writer.writeheader()
            summary_writer.writerows(summary_rows)

        print("\nFase 4 terminada.")
        print(f"Datos crudos: {RAW_CSV_PATH}")
        print(f"Resumen por repetición: {SUMMARY_CSV_PATH}")
        print(
            "La desviación dentro de cada ensayo mide la variación durante la "
            "adquisición. Para evaluar la repetibilidad entre ensayos, compara "
            "las medias de las cinco repeticiones de cada configuración."
        )
        print(
            "No se ordena un retorno adicional al finalizar; el último ensayo ya "
            "incluye el retorno a la referencia definido en la secuencia."
        )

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
