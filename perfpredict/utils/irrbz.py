import numpy as np
import spglib


def irrbz(mesh, structure, gam_shift):
    """
    Main function to run the k-point analysis.
    Args:
        mesh: List of 3 integers defining the Monkhorst-Pack mesh.
        structure: Tuple (lattice, positions, numbers) from parse_poscar.
        gam_shift: List of 3 integers defining the shift for Gamma-centered mesh.
    Returns:
        num_ir_kpoints: umber of irreducible k-points.
    """

    mapping, grid = spglib.get_ir_reciprocal_mesh(mesh, structure, is_shift=gam_shift)
    num_ir_kpoints = len(np.unique(mapping))

    return num_ir_kpoints
