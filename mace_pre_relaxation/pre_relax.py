"""Reproduce the hydroxylated silica pre-relaxation with a pretrained MACE model."""

import argparse
from pathlib import Path
from time import perf_counter


def bond_pairs(structure, neighbor_list):
    first, second, distance = neighbor_list("ijd", structure, 2.1)
    first_element = structure.numbers[first]
    second_element = structure.numbers[second]
    pairs = (first_element == 8) & (
        ((second_element == 14) & (distance < 2.0))
        | ((second_element == 1) & (distance < 1.25))
    )
    return set(zip(first[pairs], second[pairs]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local MACE-MPA-0 medium checkpoint")
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("POSCAR.initial"))
    parser.add_argument("--output", type=Path, default=Path("POSCAR.reproduced"))
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Checkpoint not found: {args.model}")

    started = perf_counter()
    import numpy as np
    import torch
    from ase.io import read, write
    from ase.neighborlist import neighbor_list
    from ase.optimize import BFGS
    from mace.calculators import mace_mp

    slab = read(args.input, format="vasp")
    initial = slab.copy()
    fixed = slab.constraints[0].get_indices()
    torch.set_num_threads(4)
    slab.calc = mace_mp(
        model=str(args.model),
        dispersion=True,
        device="cpu",
        default_dtype="float64",
    )

    def max_force():
        return float(np.linalg.norm(slab.get_forces(), axis=1).max())

    def log_step():
        print(f"Step {optimizer.nsteps}: max force {max_force():.5f} eV/A", flush=True)

    before = max_force()
    optimizer = BFGS(slab, logfile=None, maxstep=0.06)
    optimizer.attach(log_step, interval=10)
    target_force = 0.10
    optimizer.run(fmax=target_force, steps=65)
    after = max_force()
    if not np.isfinite(after) or after >= target_force:
        raise RuntimeError(f"BFGS stopped at {after:.5f} eV/A, above the force target.")

    np.testing.assert_array_equal(slab.numbers, initial.numbers)
    np.testing.assert_allclose(slab.cell, initial.cell, atol=1e-12)
    np.testing.assert_allclose(slab.positions[fixed], initial.positions[fixed], atol=1e-12)
    if bond_pairs(initial, neighbor_list) != bond_pairs(slab, neighbor_list):
        raise RuntimeError("Si–O or O–H connectivity changed between the saved endpoints.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, slab, format="vasp", direct=True, vasp5=True)
    print(f"Finished after {optimizer.nsteps} steps: {before:.5f} -> {after:.5f} eV/A")
    print(f"Elapsed: {perf_counter() - started:.1f} s")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
