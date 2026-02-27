from mp_api.client import MPRester
from pymatgen.io.vasp.sets import MPStaticSet, MPSOCSet
import random
import numpy as np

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


random.seed(a=2025)
at_range = np.arange(50, 450, 50)

# MP API key needed to use MPRester.
# https://docs.materialsproject.org/downloading-data/using-the-api/getting-started
# Accessed 10 Nov 2025.
with MPRester() as mpr:
    with open("logfile.txt", "w") as f:
        for at in at_range:
            docs = mpr.materials.summary.search(
                num_sites=[at, at + 50], fields=["material_id", "structure"]
            )
            sampled = random.sample(docs, k=min(len(docs), 10))
            f.write(f"# atoms: {at} - {at + 50}\n")
            for s in sampled:
                f.write(f"{s.material_id}\n")

                inp = MPStaticSet(
                    s.structure,
                    user_potcar_functional="PBE_52",
                    user_incar_settings={
                        "NELM": 10,
                        "RANDOM_GENERATOR": "pcg_32",
                        "NCORE": 8,
                        "LCHARG": False,
                    },
                )
                outdir = f"test/data/scf/{s.material_id}"
                write_wrapper(inp, outdir, optim_kpar=False)
                outdir = f"test/data/scf_kpar/{s.material_id}"
                write_wrapper(inp, outdir, optim_kpar=True)

                try:
                    inp = MPSOCSet(
                        s.structure,
                        user_potcar_functional="PBE_52",
                        user_incar_settings={
                            "NELM": 10,
                            "RANDOM_GENERATOR": "pcg_32",
                            "NCORE": 8,
                            "LCHARG": False,
                        },
                    )
                    outdir = f"test/data/soc/{s.material_id}"
                    write_wrapper(inp, outdir, optim_kpar=False)
                    outdir = f"test/data/soc_kpar/{s.material_id}"
                    write_wrapper(inp, outdir, optim_kpar=True)
                except Exception as exc:
                    raise Exception(
                        f"caught exception. not doing for {s.material_id}"
                    ) from exc

                inp = MPStaticSet(
                    s.structure,
                    user_potcar_functional="PBE_52",
                    user_incar_settings={
                        "NELM": 6,
                        "RANDOM_GENERATOR": "pcg_32",
                        "NCORE": 8,
                        "LCHARG": False,
                        "LHFCALC": True,
                        "NELMDL": 1,
                        "ALGO": "All",
                    },
                )
                outdir = f"test/data/hse_scf/{s.material_id}"
                write_wrapper(inp, outdir, optim_kpar=False)
                outdir = f"test/data/hse_scf_kpar/{s.material_id}"
                write_wrapper(inp, outdir, optim_kpar=True)

                try:
                    inp = MPSOCSet(
                        s.structure,
                        user_potcar_functional="PBE_52",
                        user_incar_settings={
                            "NELM": 6,
                            "RANDOM_GENERATOR": "pcg_32",
                            "NCORE": 8,
                            "LCHARG": False,
                            "LHFCALC": True,
                            "NELMDL": 1,
                            "ALGO": "All",
                        },
                    )
                    outdir = f"test/data/hse_soc/{s.material_id}"
                    write_wrapper(inp, outdir, optim_kpar=False)
                    outdir = f"test/data/hse_soc_kpar/{s.material_id}"
                    write_wrapper(inp, outdir, optim_kpar=True)
                except Exception as exc:
                    raise Exception(
                        f"caught exception. not doing for {s.material_id}"
                    ) from exc
