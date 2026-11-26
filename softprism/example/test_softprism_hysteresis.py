#!/usr/bin/env python3
"""
Prueba de histéresis de SoftPrism en varias orientaciones.

Protocolo:
- Orientaciones: 0°, 45°, 90°, 135°, 180°, 225°, 270° y 315°.
- Inclinaciones por orientación: 0°, 10°, 20°, 30° y 40°.
- 5 ciclos ascendentes-descendentes por orientación.
- Recorrido A: 0° -> 10° -> 20° -> 30° -> 40°.
- Recorrido B: 40° -> 30° -> 20° -> 10° -> 0°.
- 400 muestras por punto, tras 1 s de estabilización.

Se guardan:
1. Datos crudos de todas las muestras.
2. Resumen estadístico por orientación, inclinación, ciclo y recorrido.
3. Comparación A-B de histéresis por orientación, inclinación y ciclo.

Antes de ejecutar, calibra la IMU siguiendo el procedimiento del fabricante/proyecto.
La referencia de motor capturada al inicio no implica que el cuello esté recto.
El script imprime las consignas calculadas y exige confirmación explícita.
No se ordena un retorno automático adicional al finalizar.

Este script no ha sido probado con hardware real. Verifica físicamente los límites,
la postura de referencia y la seguridad de todas las consignas antes de ejecutarlo.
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
# 2. PARÁMETROS EXPERIMENTALES
# ============================================================

MOTOR_IDS = [1, 2, 3]
MOTOR_CONFIG = "SoftNeckMotorConfig.json"

VELOCITY = 12
ACCELERATION = 12

TARGET_ORIENTATIONS_DEG = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
TARGET_INCLINATIONS_ASCENDING_DEG = [0.0, 10.0, 20.0, 30.0, 40.0]
TARGET_INCLINATIONS_DESCENDING_DEG = [40.0, 30.0, 20.0, 10.0, 0.0]

N_CYCLES = 5
N_SAMPLES = 400
SAMPLE_PERIOD_S = 0.001
SETTLING_TIME_S = 1.0

EXAMPLES_DIR = Path(__file__).resolve().parent
CSV_DIR = EXAMPLES_DIR / "data"
CSV_DIR.mkdir(parents=True, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

RAW_CSV_PATH = CSV_DIR / f"softprism_hysteresis_raw_{TIMESTAMP}.csv"
SUMMARY_CSV_PATH = CSV_DIR / f"softprism_hysteresis_summary_{TIMESTAMP}.csv"
COMPARISON_CSV_PATH = CSV_DIR / f"softprism_hysteresis_comparison_{TIMESTAMP}.csv"


# ============================================================
# 3. FUNCIONES AUXILIARES
# ============================================================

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


def collect_samples(
    sensor,
    motors,
    orientation_target_deg,
    inclination_target_deg,
    cycle,
    route,
    step,
    writer,
    global_trial_index,
):
    """Adquiere y guarda las muestras de un punto experimental."""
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

        # Se conserva el orden de columnas principal del script de repetibilidad
        # extendida, añadiendo identificadores para poder agrupar el experimento.
        writer.writerow({
            "inclination_target_deg": inclination_target_deg,
            "orientation_target_deg": orientation_target_deg,
            "route": route,
            "step": step,
            "repetition": cycle,
            "sample": sample_idx + 1,
            "elapsed_s": f"{elapsed:.6f}",
            "imu_inclination_deg": f"{inclination:.6f}",
            "imu_orientation_deg": f"{orientation:.6f}",
            "motor_1_rad": f"{motor_positions[0]:.8f}",
            "motor_2_rad": f"{motor_positions[1]:.8f}",
            "motor_3_rad": f"{motor_positions[2]:.8f}",
            "cycle": cycle,
            "global_trial_index": global_trial_index,
        })

    return np.asarray(inclination_values), np.asarray(orientation_values)


def summarize_point(
    inclination_values,
    orientation_values,
    inclination_target_deg,
    orientation_target_deg,
    route,
    cycle,
    step,
):
    """Calcula estadísticas del punto medido."""
    inc_mean = float(np.mean(inclination_values))
    inc_std = (
        float(np.std(inclination_values, ddof=1))
        if len(inclination_values) > 1 else 0.0
    )
    ori_mean = circular_mean_deg(orientation_values)
    ori_std = circular_std_deg(orientation_values)
    inc_error = inc_mean - inclination_target_deg

    # En theta=0°, phi no es un ángulo de flexión bien definido.
    if inclination_target_deg == 0.0:
        ori_error = float("nan")
    else:
        ori_error = wrap_angle_deg(ori_mean - orientation_target_deg)

    return {
        "inclination_target_deg": inclination_target_deg,
        "orientation_target_deg": orientation_target_deg,
        "route": route,
        "cycle": cycle,
        "step": step,
        "n_samples": len(inclination_values),
        "inclination_mean_deg": f"{inc_mean:.6f}",
        "inclination_std_within_trial_deg": f"{inc_std:.6f}",
        "orientation_circular_mean_deg": f"{ori_mean:.6f}",
        "orientation_circular_std_within_trial_deg": f"{ori_std:.6f}",
        "inclination_error_mean_deg": f"{inc_error:.6f}",
        "orientation_error_circular_mean_deg": f"{ori_error:.6f}",
    }


# ============================================================
# 4. EXPERIMENTO
# ============================================================

def main():
    motors = SystemMotors(3)
    sensor = Sensor()
    sensor_started = False
    motors_started = False

    try:
        print("Inicializando motores...")
        motors.loadMotors(MOTOR_IDS, MOTOR_CONFIG)
        motors.startMotors()
        motors_started = True
        motors.setupPositionsMode(VELOCITY, ACCELERATION)
        time.sleep(0.5)

        reference_positions = np.asarray(list(motors.getPositions()), dtype=float)
        if reference_positions.shape != (3,) or not np.all(np.isfinite(reference_positions)):
            raise ValueError("No se pudieron leer tres posiciones iniciales válidas.")
        print("Referencia inicial de motores [rad]:", np.round(reference_positions, 6))

        print("\nIniciando lectura del IMU...")
        sensor.sensorStream()
        sensor_started = True
        time.sleep(1.0)
        inclination_initial, orientation_initial = read_imu(sensor)
        print(
            f"IMU inicial: inclinación={inclination_initial:.2f}°, "
            f"orientación={orientation_initial:.2f}°"
        )
        print(
            "Confirma que has calibrado la IMU siguiendo el procedimiento "
            "correspondiente antes de iniciar la adquisición."
        )

        # Precalcular todas las consignas antes de permitir el movimiento.
        targets = {}
        print("\n========== CONSIGNAS DE TODAS LAS CONFIGURACIONES ==========")
        for orientation_deg in TARGET_ORIENTATIONS_DEG:
            print(f"\nOrientación objetivo: {orientation_deg:.1f}°")
            for inclination_deg in TARGET_INCLINATIONS_ASCENDING_DEG:
                _, lengths, motor_target = calculate_motor_target(
                    inclination_deg, orientation_deg
                )
                print(f"  Inclinación objetivo: {inclination_deg:.1f}°")
                print("    Longitudes de tendón [m]:", np.round(lengths, 6))
                print("    Consignas motor [rad]:", np.round(motor_target, 6))
                print("    Consignas motor [deg]:", np.round(np.rad2deg(motor_target), 2))
                targets[(orientation_deg, inclination_deg)] = motor_target

        points_per_cycle = (
            len(TARGET_INCLINATIONS_ASCENDING_DEG)
            + len(TARGET_INCLINATIONS_DESCENDING_DEG)
        )
        total_points = len(TARGET_ORIENTATIONS_DEG) * N_CYCLES * points_per_cycle
        total_samples = total_points * N_SAMPLES
        print("\n========== RESUMEN DEL EXPERIMENTO ==========")
        print(f"Orientaciones: {len(TARGET_ORIENTATIONS_DEG)}")
        print(f"Inclinaciones por orientación: {len(TARGET_INCLINATIONS_ASCENDING_DEG)}")
        print(f"Ciclos por orientación: {N_CYCLES}")
        print(f"Puntos de adquisición: {total_points}")
        print(f"Muestras por punto: {N_SAMPLES}")
        print(f"Total de muestras previsto: {total_samples}")
        print(
            "\nSEGURIDAD: comprueba físicamente la referencia, las consignas y "
            "los límites del sistema. La referencia inicial no garantiza que "
            "el cuello esté recto. No se hará retorno automático al terminar."
        )

        confirmation = input(
            "Si la IMU está calibrada y todas las consignas son seguras, "
            "escribe HISTERESIS para comenzar: "
        ).strip()
        if confirmation != "HISTERESIS":
            print("Prueba cancelada: no se ha enviado ninguna consigna objetivo.")
            return

        raw_fields = [
            "inclination_target_deg",
            "orientation_target_deg",
            "route",
            "step",
            "repetition",
            "sample",
            "elapsed_s",
            "imu_inclination_deg",
            "imu_orientation_deg",
            "motor_1_rad",
            "motor_2_rad",
            "motor_3_rad",
            "cycle",
            "global_trial_index",
        ]
        summary_fields = [
            "inclination_target_deg",
            "orientation_target_deg",
            "route",
            "cycle",
            "step",
            "n_samples",
            "inclination_mean_deg",
            "inclination_std_within_trial_deg",
            "orientation_circular_mean_deg",
            "orientation_circular_std_within_trial_deg",
            "inclination_error_mean_deg",
            "orientation_error_circular_mean_deg",
        ]

        summary_rows = []
        global_trial_index = 0

        with RAW_CSV_PATH.open("w", newline="", encoding="utf-8") as raw_file:
            raw_writer = csv.DictWriter(raw_file, fieldnames=raw_fields)
            raw_writer.writeheader()

            # Completar todos los ciclos de una orientación antes de cambiar
            # a la siguiente. A y B son consecutivos dentro de cada ciclo.
            for orientation_deg in TARGET_ORIENTATIONS_DEG:
                print(f"\n{'=' * 12} ORIENTACIÓN {orientation_deg:.1f}° {'=' * 12}")

                for cycle in range(1, N_CYCLES + 1):
                    print(f"\n--- Ciclo {cycle}/{N_CYCLES}, orientación {orientation_deg:.1f}° ---")

                    route_definitions = [
                        ("A_ascendente", TARGET_INCLINATIONS_ASCENDING_DEG),
                        ("B_descendente", TARGET_INCLINATIONS_DESCENDING_DEG),
                    ]

                    for route, inclinations in route_definitions:
                        print(f"\nRecorrido {route}")
                        for step, inclination_target in enumerate(inclinations, start=1):
                            global_trial_index += 1
                            motor_target = targets[(orientation_deg, inclination_target)]
                            print(
                                f"  Punto {global_trial_index}/{total_points}: "
                                f"theta={inclination_target:.1f}°, "
                                f"phi={orientation_deg:.1f}°"
                            )

                            motors.setPositions(motor_target)
                            time.sleep(SETTLING_TIME_S)

                            inc_values, ori_values = collect_samples(
                                sensor=sensor,
                                motors=motors,
                                orientation_target_deg=orientation_deg,
                                inclination_target_deg=inclination_target,
                                cycle=cycle,
                                route=route,
                                step=step,
                                writer=raw_writer,
                                global_trial_index=global_trial_index,
                            )
                            raw_file.flush()

                            summary_rows.append(
                                summarize_point(
                                    inc_values,
                                    ori_values,
                                    inclination_target,
                                    orientation_deg,
                                    route,
                                    cycle,
                                    step,
                                )
                            )

                            print(
                                f"    Media IMU: inclinación={np.mean(inc_values):.2f}°; "
                                f"orientación circular={circular_mean_deg(ori_values):.2f}°"
                            )

        # Guardar resumen por punto y recorrido.
        with SUMMARY_CSV_PATH.open("w", newline="", encoding="utf-8") as summary_file:
            summary_writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
            summary_writer.writeheader()
            summary_writer.writerows(summary_rows)

        # Comparar A y B dentro del mismo ciclo y configuración objetivo.
        summary_index = {
            (
                row["orientation_target_deg"],
                row["inclination_target_deg"],
                row["cycle"],
                row["route"],
            ): row
            for row in summary_rows
        }
        comparison_fields = [
            "orientation_target_deg",
            "inclination_target_deg",
            "cycle",
            "inclination_mean_ascending_deg",
            "inclination_mean_descending_deg",
            "inclination_hysteresis_A_minus_B_deg",
            "orientation_mean_ascending_deg",
            "orientation_mean_descending_deg",
            "orientation_difference_circular_A_minus_B_deg",
            "orientation_comparison_valid",
        ]
        comparison_rows = []

        for orientation_deg in TARGET_ORIENTATIONS_DEG:
            for inclination_deg in TARGET_INCLINATIONS_ASCENDING_DEG:
                for cycle in range(1, N_CYCLES + 1):
                    row_a = summary_index[
                        (orientation_deg, inclination_deg, cycle, "A_ascendente")
                    ]
                    row_b = summary_index[
                        (orientation_deg, inclination_deg, cycle, "B_descendente")
                    ]

                    inc_a = float(row_a["inclination_mean_deg"])
                    inc_b = float(row_b["inclination_mean_deg"])
                    ori_a = float(row_a["orientation_circular_mean_deg"])
                    ori_b = float(row_b["orientation_circular_mean_deg"])
                    orientation_valid = inclination_deg != 0.0

                    comparison_rows.append({
                        "orientation_target_deg": orientation_deg,
                        "inclination_target_deg": inclination_deg,
                        "cycle": cycle,
                        "inclination_mean_ascending_deg": f"{inc_a:.6f}",
                        "inclination_mean_descending_deg": f"{inc_b:.6f}",
                        "inclination_hysteresis_A_minus_B_deg": f"{inc_a - inc_b:.6f}",
                        "orientation_mean_ascending_deg": f"{ori_a:.6f}",
                        "orientation_mean_descending_deg": f"{ori_b:.6f}",
                        "orientation_difference_circular_A_minus_B_deg": (
                            f"{wrap_angle_deg(ori_a - ori_b):.6f}"
                            if orientation_valid else ""
                        ),
                        "orientation_comparison_valid": orientation_valid,
                    })

        with COMPARISON_CSV_PATH.open("w", newline="", encoding="utf-8") as comparison_file:
            comparison_writer = csv.DictWriter(
                comparison_file, fieldnames=comparison_fields
            )
            comparison_writer.writeheader()
            comparison_writer.writerows(comparison_rows)

        print("\nExperimento de histéresis terminado.")
        print(f"Datos crudos: {RAW_CSV_PATH}")
        print(f"Resumen por punto: {SUMMARY_CSV_PATH}")
        print(f"Comparación A-B por ciclo: {COMPARISON_CSV_PATH}")
        print(
            "Compara los cinco valores de histéresis de cada configuración. "
            "La variabilidad dentro de las 400 muestras y la variabilidad entre "
            "ciclos son medidas distintas."
        )
        print(
            "La orientación a inclinación 0° se registra, pero no se interpreta "
            "como orientación del plano de flexión."
        )
        print("No se ordena un retorno automático adicional al finalizar.")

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
