from mp_api.client import MPRester
from pymatgen.io.vasp.sets import MPStaticSet

from perfpredict.apps.vasp import VASPPredict
from perfpredict.utils.maths import remove_odd_factors


def write_wrapper(inp, outdir, optim_kpar):
    """
    Inputs
        inp: VaspInputSet object
        outdir: (str) path to output directory
        optim_kpar: (boolean) whether or not to use most optimal KPAR

    Writes VaspInputSet object information to outdir, and appends a KPAR
    value.
    """
    inp.write_input(outdir)
    pred = VASPPredict(input_dir=outdir)
    with open(f"{outdir}/INCAR", "a") as f2:
        if optim_kpar is True:
            f2.write(f"KPAR = {int(pred.num_kpoints)}")
        else:
            f2.write(f"KPAR = {remove_odd_factors(int(pred.num_kpoints))}")


ids = []

with open("logfile.txt", "r") as f:
    for line in f:
        if line[0] == "#":
            continue
        else:
            ids.append(line.strip("\n"))

print(ids)
# MP API key needed to use MPRester.
# https://docs.materialsproject.org/downloading-data/using-the-api/getting-started
# Accessed 10 Nov 2025.
with MPRester() as mpr:
    docs = mpr.materials.summary.search(
        material_ids=ids, fields=["material_id", "structure"]
    )
    for s in docs:
        # no spin, no LDA+U
        inp = MPStaticSet(
            s.structure,
            user_potcar_functional="PBE_52",
            user_incar_settings={
                "NELM": 10,
                "RANDOM_GENERATOR": "pcg_32",
                "NCORE": 8,
                "LCHARG": False,
                "ISPIN": 1,
                "LDAU": False,
            },
        )
        outdir = f"test/data/01_ispin1_noldau/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=False)
        outdir = f"test/data/01_ispin1_noldau_kpar/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=True)

        # no spin, with LDA+U
        inp = MPStaticSet(
            s.structure,
            user_potcar_functional="PBE_52",
            user_incar_settings={
                "NELM": 10,
                "RANDOM_GENERATOR": "pcg_32",
                "NCORE": 8,
                "LCHARG": False,
                "ISPIN": 1,
            },
        )
        outdir = f"test/data/02_ispin1/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=False)
        outdir = f"test/data/02_ispin1_kpar/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=True)

        # with spin, no LDA+U
        inp = MPStaticSet(
            s.structure,
            user_potcar_functional="PBE_52",
            user_incar_settings={
                "NELM": 10,
                "RANDOM_GENERATOR": "pcg_32",
                "NCORE": 8,
                "LCHARG": False,
                "LDAU": False,
            },
        )
        outdir = f"test/data/03_noldau/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=False)
        outdir = f"test/data/03_noldau_kpar/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=True)

        # algo normal, all
        inp = MPStaticSet(
            s.structure,
            user_potcar_functional="PBE_52",
            user_incar_settings={
                "NELM": 10,
                "RANDOM_GENERATOR": "pcg_32",
                "NCORE": 8,
                "LCHARG": False,
                "ALGO": "Normal",
            },
        )
        outdir = f"test/data/04_algo_normal/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=False)
        outdir = f"test/data/04_algo_normal_kpar/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=True)

        # prec normal
        inp = MPStaticSet(
            s.structure,
            user_potcar_functional="PBE_52",
            user_incar_settings={
                "NELM": 10,
                "RANDOM_GENERATOR": "pcg_32",
                "NCORE": 8,
                "LCHARG": False,
                "PREC": "Normal",
            },
        )
        outdir = f"test/data/05_prec_normal/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=False)
        outdir = f"test/data/05_prec_normal_kpar/{s.material_id}"
        write_wrapper(inp, outdir, optim_kpar=True)
