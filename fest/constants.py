"""Paths and chemistry constants."""
import pathlib

PKG_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent
CONFIG_DIR = REPO_DIR / "configs"

# Peak vector element order (same as FLARE)
ELEMENTS = ("H", "C", "O", "N", "P", "S", "Cl", "F", "Br", "I", "B", "As", "Si", "Se")
HEAVY_ELEMENTS = ELEMENTS[1:]

# Per-element count scaling (same as FLARE)
FORMULA_NORM = (102.0, 59.0, 25.0, 13.0, 3.0, 6.0, 6.0, 17.0, 4.0, 4.0, 1.0, 1.0, 5.0, 2.0)

PRECURSOR_INTENSITY = 1.1
PAD_VALUE = -5.0

MONO_MASS = {
    "H": 1.00782503207, "C": 12.0, "O": 15.99491461956, "N": 14.0030740048,
    "P": 30.97376163, "S": 31.97207100, "Cl": 34.96885268, "F": 18.99840322,
    "Br": 78.9183371, "I": 126.904473, "B": 11.0093054, "As": 74.9215965,
    "Si": 27.9769265325, "Se": 79.9165213,
}
