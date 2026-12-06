"""Tibia pose relative to the femur, from 3D positions of skin tattoos.

The thigh tattoos and the shank tattoos are each treated as a rigid body. A calibration records where the
tattoos and the bone are at one pose. In every later frame, a Kabsch fit finds how the tattoos have moved
since then, and the bone is assumed to have moved the same way. See README.md.
"""
