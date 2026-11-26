import numpy as np

from softprism import Geometry, Material, ActuationConfig, SoftPrism


# ---------------------------------------------------------
# Robot configuration
# ---------------------------------------------------------

geometry = Geometry(
    length=0.105,
    n_prisms=5,
    prism_side=0.07, # prism side
    prism_thickness=0.0145, # prism thickness
    backbone_radius=0.009  # backbone radius 
)

material = Material(
    backbone_mass=0.03,
    prism_mass=0.01,
    young_modulus=2e6
)

actuation_config = ActuationConfig(
    n_tendons=3,
    tendon_distance=0.03 # tendon distance to the backbone center (m)
)

robot = SoftPrism(
    geometry,
    material,
    actuation_config
)


# ---------------------------------------------------------
# Static configuration
# ---------------------------------------------------------

theta_deg = 20.0
phi_deg = 90.0

theta = np.deg2rad(theta_deg)
phi = np.deg2rad(phi_deg)

q = np.array([theta, phi])


# ---------------------------------------------------------
# Calculate tendon lengths
# ---------------------------------------------------------

tendon_lengths = robot.actuation.tendon_lengths(q)


# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

print("\n======================================")
print(" STATIC TENDON LENGTH TEST")
print("======================================")

print(f"Theta: {theta_deg:.3f} deg")
print(f"Phi:   {phi_deg:.3f} deg")

print("\nTendon lengths:")

for i, length in enumerate(tendon_lengths, start=1):
    print(f"  Tendon {i}: {length:.6f} m")

print("\nIn millimeters:")

for i, length in enumerate(tendon_lengths, start=1):
    print(f"  Tendon {i}: {length * 1000:.3f} mm")

print("======================================\n")