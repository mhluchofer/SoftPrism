import numpy as np
import numpy as np


def J_L1_func(theta, phi, R_c):
    return np.array([
        R_c * np.cos(phi), -R_c * theta * np.sin(phi)
    ])


def J_L2_func(theta, phi, R_c):
    gamma = np.pi / 3.0

    return np.array([
        -R_c * np.cos(phi + gamma), R_c * theta * np.sin(phi + gamma)
    ])


def J_L3_func(theta, phi, R_c):
    gamma = np.pi / 3.0

    return np.array([
        -R_c * np.cos(phi - gamma), R_c * theta * np.sin(phi - gamma)
    ])


def J_L_func_api(theta, phi, R_c):
    """
    Calculate the tendon-length Jacobian.

    Parameters
    ----------
    theta : float
        Backbone bending angle [rad].
    phi : float
        Sensor orientation [rad].
    R_c : float
        Radial distance from the backbone to the tendons [m].

    Returns
    -------
    numpy.ndarray
        Jacobian matrix of shape (3, 2).
        Rows correspond to tendons [1, 2, 3].
        Columns correspond to coordinates [theta, phi].
    """

    return np.array([
        J_L1_func(theta, phi, R_c),
        J_L2_func(theta, phi, R_c),
        J_L3_func(theta, phi, R_c)
    ])

def tendon_lengths_api(theta, phi, L, R_c):
    """
    Calculate the lengths of three tendons routed around a PCC backbone.

    Parameters
    ----------
    theta : float
        Backbone bending angle [rad].
    phi : float
        Bending-plane orientation [rad].
    L : float
        Backbone length [m].
    R_c : float
        Radial distance from the backbone to the tendons [m].

    Returns
    -------
    numpy.ndarray
        Tendon lengths [m]: [L1, L2, L3].
    """

    # Tendon 1
    L1 = L + R_c * theta * np.cos(phi)

    # Tendon 2
    L2 = L - R_c * theta * np.cos(phi + np.pi / 3.0)

    # Tendon 3
    L3 = L - R_c * theta * np.cos(phi - np.pi / 3.0)

    return np.array([L1, L2, L3])