#!/usr/bin/env python3
"""
Pruebas matemáticas de la API pública de SoftPrism.Kinematics.

Uso:
    python3 test_kinematics_math.py

Este script importa Kinematics desde softprism. No carga kinematics.py
directamente ni utiliza un RobotStub.

Comprueba:
- Cinemática PCC en posición recta.
- Propiedades de la matriz de rotación.
- Transformación homogénea.
- Jacobiano lineal frente a diferencias finitas.
- Jacobiano angular frente a diferencias finitas de la rotación.
- Velocidad angular.
- Cinemática inversa exacta y aproximada.
- Compatibilidad de la interfaz legacy forward().

Las pruebas matemáticas no sustituyen la validación física experimental.
"""

import sys
import traceback

import numpy as np

from softprism import Geometry, Material, ActuationConfig, SoftPrism
from softprism.kinematics import Kinematics


# ---------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------

L = 0.105
THETA_EPS = 1e-6
FD_STEP = 1e-6
FD_STEP_THETA_ZERO = 1e-5

geometry = Geometry(
    length=L,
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

actuation = ActuationConfig(
    n_tendons=3,
    tendon_distance=0.03,
)

robot = SoftPrism(geometry, material, actuation)
kinematics = Kinematics(robot)


# ---------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------

passed = 0
failed = 0


def check(name, condition, details=""):
    """Registra una comprobación sin detener el resto del conjunto."""
    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name}")
    else:
        failed += 1
        print(f"[FAIL] {name}")
        if details:
            print(f"       {details}")


def finite_difference_position(s, theta, phi, h=FD_STEP):
    """Calcula numéricamente dr/dq mediante diferencias centrales."""
    p_theta_plus = kinematics.backbone_position(s, theta + h, phi)
    p_theta_minus = kinematics.backbone_position(s, theta - h, phi)
    p_phi_plus = kinematics.backbone_position(s, theta, phi + h)
    p_phi_minus = kinematics.backbone_position(s, theta, phi - h)

    dtheta = (p_theta_plus - p_theta_minus) / (2.0 * h)
    dphi = (p_phi_plus - p_phi_minus) / (2.0 * h)
    return np.column_stack((dtheta, dphi))


def skew_to_vector(S):
    """Extrae [wx, wy, wz] de una matriz antisimétrica [omega x]."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def finite_difference_angular_jacobian(theta, phi, h=FD_STEP):
    """
    Estima J_omega columna por columna a partir de Rdot R^T = [omega x].
    Cada columna corresponde a derivar R respecto de theta o phi.
    """
    result = np.zeros((3, 2))

    for j, (dtheta, dphi) in enumerate(((h, 0.0), (0.0, h))):
        R_plus = kinematics.rotation_matrix(theta + dtheta, phi + dphi)
        R_minus = kinematics.rotation_matrix(theta - dtheta, phi - dphi)
        R_dot = (R_plus - R_minus) / (2.0 * h)
        omega_skew = R_dot @ kinematics.rotation_matrix(theta, phi).T
        omega_skew = 0.5 * (omega_skew - omega_skew.T)
        result[:, j] = skew_to_vector(omega_skew)

    return result


# ---------------------------------------------------------------------
# Pruebas
# ---------------------------------------------------------------------

print("=" * 72)
print("PRUEBAS MATEMÁTICAS DE SOFTPRISM.KINEMATICS")
print("=" * 72)
print(f"SoftPrism geometry length: {geometry.length:.6f} m")
print(f"Kinematics class: {type(kinematics).__module__}.{type(kinematics).__name__}")
print()


# 1. Configuración recta: la punta está en [0, 0, L].
p0 = kinematics.tip_position(0.0, 0.7)
check(
    "Punta en configuración recta = [0, 0, L]",
    np.allclose(p0, [0.0, 0.0, L], atol=1e-12),
    f"Resultado: {p0}",
)

# 2. Toda la columna vertebral está sobre el eje z cuando theta=0.
straight_points = [
    kinematics.backbone_position(s, 0.0, 1.2)
    for s in (0.0, 0.25 * L, 0.5 * L, L)
]
straight_expected = [
    np.array([0.0, 0.0, s])
    for s in (0.0, 0.25 * L, 0.5 * L, L)
]
check(
    "Backbone recto para varios valores de s",
    all(np.allclose(a, b, atol=1e-12) for a, b in zip(straight_points, straight_expected)),
    f"Resultados: {straight_points}",
)

# 3. La punta es finita y no está más lejos que la longitud del backbone.
tip_samples = [
    kinematics.tip_position(theta, phi)
    for theta, phi in (
        (0.02, 0.0),
        (0.1, 0.7),
        (0.3, -1.2),
        (0.7, 2.4),
        (1.2, -2.1),
    )
]
tip_finite = all(np.all(np.isfinite(p)) for p in tip_samples)
tip_bounded = all(np.linalg.norm(p) <= L + 1e-10 for p in tip_samples)
check(
    "Posiciones de punta finitas y dentro de la longitud del backbone",
    tip_finite and tip_bounded,
    f"Normas: {[float(np.linalg.norm(p)) for p in tip_samples]}",
)

# 4. R es una matriz de rotación válida.
rotation_samples = ((0.0, 0.0), (0.1, 0.4), (0.7, -1.1), (1.2, 2.2))
rotation_errors = []
for theta, phi in rotation_samples:
    R = kinematics.rotation_matrix(theta, phi)
    rotation_errors.append(
        max(
            np.linalg.norm(R.T @ R - np.eye(3), ord="fro"),
            abs(np.linalg.det(R) - 1.0),
        )
    )
check(
    "Matriz de rotación ortogonal con determinante +1",
    max(rotation_errors) < 1e-12,
    f"Error máximo: {max(rotation_errors):.3e}",
)

# 5. Para theta=0, la orientación es identidad.
R0 = kinematics.rotation_matrix(0.0, 1.7)
check(
    "Rotación identidad cuando theta=0",
    np.allclose(R0, np.eye(3), atol=1e-12),
    f"R(0, phi)=\n{R0}",
)

# 6. La transformación homogénea reúne R y p en una matriz 4x4.
theta, phi = 0.35, -0.8
T = kinematics.homogeneous_transform(theta, phi)
p = kinematics.tip_position(theta, phi)
R = kinematics.rotation_matrix(theta, phi)
homogeneous_ok = (
    T.shape == (4, 4)
    and np.allclose(T[:3, :3], R, atol=1e-12)
    and np.allclose(T[:3, 3], p, atol=1e-12)
    and np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-12)
)
check(
    "Transformación homogénea 4x4 consistente",
    homogeneous_ok,
    f"T=\n{T}",
)

# 7. Jv analítico frente a diferencias finitas para theta distinto de cero.
jv_cases = (
    (0.03, 0.2, 0.3 * L),
    (0.1, -1.0, 0.7 * L),
    (0.4, 1.4, L),
    (0.8, -2.0, 0.6 * L),
)
jv_errors = []
for theta, phi, s in jv_cases:
    J_analytic = kinematics.linear_velocity_jacobian(s, theta, phi)
    J_numeric = finite_difference_position(s, theta, phi)
    jv_errors.append(np.linalg.norm(J_analytic - J_numeric, ord="fro"))
check(
    "Jacobiano lineal Jv frente a diferencias finitas",
    max(jv_errors) < 2e-7,
    f"Error Frobenius máximo: {max(jv_errors):.3e}",
)

# 8. Límite analítico de Jv en theta=0.
theta, phi, s = 0.0, 0.9, 0.8 * L
J_analytic = kinematics.linear_velocity_jacobian(s, theta, phi)
J_numeric = finite_difference_position(
    s, theta, phi, h=FD_STEP_THETA_ZERO
)
jv_zero_error = np.linalg.norm(J_analytic - J_numeric, ord="fro")
check(
    "Jacobiano lineal en theta=0 frente a diferencias finitas",
    jv_zero_error < 2e-7,
    f"Error Frobenius: {jv_zero_error:.3e}",
)

# 9. Jomega analítico frente a derivada numérica de R.
jw_cases = ((0.1, 0.4), (0.5, -1.0), (1.0, 2.0), (0.0, 0.7))
jw_errors = []
for theta, phi in jw_cases:
    J_analytic = kinematics.angular_velocity_jacobian(theta, phi)
    J_numeric = finite_difference_angular_jacobian(theta, phi)
    jw_errors.append(np.linalg.norm(J_analytic - J_numeric, ord="fro"))
check(
    "Jacobiano angular Jomega frente a diferencias finitas de R",
    max(jw_errors) < 2e-7,
    f"Error Frobenius máximo: {max(jw_errors):.3e}",
)

# 10. angular_velocity coincide con Jomega @ qdot.
theta, phi = 0.6, -0.3
theta_dot, phi_dot = 0.12, -0.25
omega = kinematics.angular_velocity(theta, phi, theta_dot, phi_dot)
omega_expected = kinematics.angular_velocity_jacobian(theta, phi) @ np.array(
    [theta_dot, phi_dot]
)
check(
    "Velocidad angular = Jomega @ qdot",
    np.allclose(omega, omega_expected, atol=1e-12),
    f"omega={omega}, esperado={omega_expected}",
)

# 11. Inversa exacta reconstruye objetivos generados por la cinemática directa.
ik_cases = (
    (0.08, 0.4),
    (0.2, -1.1),
    (0.45, 1.8),
    (0.7, -2.2),
)
ik_errors = []
ik_converged = True
for theta_true, phi_true in ik_cases:
    target = kinematics.tip_position(theta_true, phi_true)
    theta_est, phi_est, iterations, residual = kinematics.inverse_exact(
        target,
        theta0=max(0.01, theta_true * 0.8),
        phi0=phi_true + 0.15,
    )
    ik_errors.append(float(residual))
    if residual >= 1e-8:
        ik_converged = False
check(
    "Cinemática inversa exacta para objetivos PCC alcanzables",
    ik_converged,
    f"Residuos: {[f'{e:.3e}' for e in ik_errors]}",
)

# 12. La inversa aproximada produce resultados finitos y se cuantifica el error.
approx_cases = ((0.02, 0.2), (0.05, -0.7), (0.1, 1.2), (0.2, -2.0), (0.3, 2.5))
approx_errors = []
approx_finite = True
for theta_true, phi_true in approx_cases:
    target = kinematics.tip_position(theta_true, phi_true)
    theta_est, phi_est = kinematics.inverse_approx(target[0], target[1])
    if not (np.isfinite(theta_est) and np.isfinite(phi_est)):
        approx_finite = False
        continue
    reconstructed = kinematics.tip_position(theta_est, phi_est)
    approx_errors.append(float(np.linalg.norm(target - reconstructed)))
check(
    "Inversa aproximada produce soluciones finitas",
    approx_finite and len(approx_errors) == len(approx_cases),
    f"Errores de posición (m): {[f'{e:.3e}' for e in approx_errors]}",
)
if approx_errors:
    print(
        "       Nota: el error de posición de inverse_approx se informa, "
        "pero no se interpreta como cero porque es una aproximación."
    )

# 13. forward() mantiene compatibilidad con tip_position().
theta, phi = 0.25, 0.9
forward_result = np.asarray(kinematics.forward(theta, phi), dtype=float)
tip_result = kinematics.tip_position(theta, phi)
check(
    "forward() coincide con tip_position()",
    np.allclose(forward_result, tip_result, atol=1e-12),
    f"forward={forward_result}, tip={tip_result}",
)

# 14. Validación de dimensiones y valores finitos de los jacobianos.
theta, phi, s = 0.22, -0.4, 0.75 * L
Jv = kinematics.linear_velocity_jacobian(s, theta, phi)
Jw = kinematics.angular_velocity_jacobian(theta, phi)
jacobians_ok = (
    Jv.shape == (3, 2)
    and Jw.shape == (3, 2)
    and np.all(np.isfinite(Jv))
    and np.all(np.isfinite(Jw))
)
check(
    "Jacobianos con dimensiones 3x2 y valores finitos",
    jacobians_ok,
    f"Jv.shape={Jv.shape}, Jomega.shape={Jw.shape}",
)

# 15. Comprobación de periodicidad de phi para posición y orientación.
theta, phi = 0.42, 0.37
p_a = kinematics.tip_position(theta, phi)
p_b = kinematics.tip_position(theta, phi + 2.0 * np.pi)
R_a = kinematics.rotation_matrix(theta, phi)
R_b = kinematics.rotation_matrix(theta, phi + 2.0 * np.pi)
periodic_ok = (
    np.allclose(p_a, p_b, atol=1e-12)
    and np.allclose(R_a, R_b, atol=1e-12)
)
check(
    "Periodicidad de posición y orientación respecto a phi",
    periodic_ok,
    f"Error posición={np.linalg.norm(p_a-p_b):.3e}, "
    f"error rotación={np.linalg.norm(R_a-R_b):.3e}",
)

# 16. La posición en s=0 debe ser el origen para cualquier configuración.
origin_cases = ((0.0, 0.0), (0.3, 1.2), (1.0, -2.0))
origin_ok = all(
    np.allclose(kinematics.backbone_position(0.0, theta, phi), np.zeros(3), atol=1e-12)
    for theta, phi in origin_cases
)
check(
    "Backbone en s=0 coincide con el origen",
    origin_ok,
)


# ---------------------------------------------------------------------
# Resumen
# ---------------------------------------------------------------------

print()
print("=" * 72)
print(f"RESULTADO: {passed}/{passed + failed} comprobaciones superadas; {failed} fallidas.")
print("=" * 72)

if failed:
    sys.exit_code = 1
    raise SystemExit(1)
