"""
quantum_or_lib/arithmetic/_building_blocks.py

Private MAJ/UMA gate families used by adders and subtractors.
Not part of the public API — import from adders.py or subtractors.py instead.

All functions modify a QCircuit in place.
"""

from quantum_or_lib.core.circuit import QCircuit


# ---------------------------------------------------------------------------
# Unconditional MAJ / UMA
# ---------------------------------------------------------------------------


def _maj(qc: QCircuit, c, a, b):
    """Majority gate: (c, a, b) → (c⊕b, a⊕b, MAJ(c,a,b))"""
    qc.cx(a, b)
    qc.cx(a, c)
    qc.ccx(c, b, a)


def _uma(qc: QCircuit, c, a, b):
    """Unmajority-and-add."""
    qc.ccx(c, b, a)
    qc.cx(a, c)
    qc.cx(c, b)


def _un_maj(qc: QCircuit, c, a, b):
    """Inverse of _maj."""
    qc.ccx(c, b, a)
    qc.cx(a, c)
    qc.cx(a, b)


def _un_uma(qc: QCircuit, c, a, b):
    """Inverse of _uma."""
    qc.cx(c, b)
    qc.cx(a, c)
    qc.ccx(c, b, a)


# ---------------------------------------------------------------------------
# Controlled MAJ / UMA
# Used by cadd, csubs — each CX becomes MCX with extra control qubit
# ---------------------------------------------------------------------------


def _cmaj(qc: QCircuit, ctrl, c, a, b, ancillas=None):
    """Controlled MAJ."""
    qc.mcx([ctrl, a], b, ancillas)
    qc.mcx([ctrl, a], c, ancillas)
    qc.mcx([ctrl, c, b], a, ancillas)


def _cuma(qc: QCircuit, ctrl, c, a, b, ancillas=None):
    """Controlled UMA."""
    qc.mcx([ctrl, c, b], a, ancillas)
    qc.mcx([ctrl, a], c, ancillas)
    qc.mcx([ctrl, c], b, ancillas)


def _un_cmaj(qc: QCircuit, ctrl, c, a, b, ancillas=None):
    """Inverse controlled MAJ."""
    qc.mcx([ctrl, c, b], a, ancillas)
    qc.mcx([ctrl, a], c, ancillas)
    qc.mcx([ctrl, a], b, ancillas)


def _un_cuma(qc: QCircuit, ctrl, c, a, b, ancillas=None):
    """Inverse controlled UMA."""
    qc.mcx([ctrl, c], b, ancillas)
    qc.mcx([ctrl, a], c, ancillas)
    qc.mcx([ctrl, c, b], a, ancillas)
