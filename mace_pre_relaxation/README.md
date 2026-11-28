# MACE pre-relaxation of hydroxylated amorphous silica

A pretrained MACE-MPA-0 medium checkpoint with PBE D3(BJ) dispersion was used for fixed-cell geometry pre-relaxation of a Si₃₆O₇₉H₁₄ slab. The 24 atoms initially within 2.8 Å of the slab bottom were fixed. ASE BFGS relaxed the other 105 atoms with a maximum displacement of 0.06 Å per step and a maximum-force target of 0.10 eV/Å.

## Saved results

The original run took **168.8 s** on a local Windows CPU with four PyTorch threads, including initialization and output. It reached the force target in **61 BFGS steps**.

| Quantity | Initial | Pre-relaxed |
| --- | ---: | ---: |
| Maximum mobile-atom force (eV/Å) | 1.40460 | 0.08988 |
| RMS mobile-atom force magnitude (eV/Å) | 0.35116 | 0.03869 |
| MACE+D3(BJ) potential energy (eV per cell) | −958.86504 | −960.35723 |
| Si–O pairs | 144 | 144 |
| O–H pairs | 14 | 14 |

The pair identities agree between the two saved geometries using distance cutoffs of 2.0 Å for Si–O and 1.25 Å for O–H. The largest displacement was 1.397 Å for H119. Its bond to O39 changed from 0.970 Å to 0.975 Å, and the bond direction rotated by about 84°. Positions were saved at both endpoints. Force values were logged at steps 0, 10, 20, 30, 40, 50, 60 and 61.

![Maximum force at logged steps and per-atom displacement between the saved geometries](results/mace_pre_relaxation.png)

| File | Contents |
| --- | --- |
| [`POSCAR.initial`](POSCAR.initial) | Original hydroxylated slab with selective dynamics flags |
| [`POSCAR.mace`](POSCAR.mace) | Geometry saved at the end of the original run |
| [`pre_relax.py`](pre_relax.py) | BFGS calculation using the pretrained checkpoint |
| [`results/analyze.py`](results/analyze.py) | Endpoint energy, force and connectivity audit and figure generation |
| [`results/logged_steps.csv`](results/logged_steps.csv) | Recorded optimization checkpoints |
| [`results/endpoint_summary.csv`](results/endpoint_summary.csv) | Energies, forces, displacements and bond lengths summarized by endpoint |
| [`results/per_atom.csv`](results/per_atom.csv) | Atom positions, displacements, fixed flags and raw force components |
| [`results/bond_lengths.csv`](results/bond_lengths.csv) | Indexed Si–O and O–H pairs and both endpoint bond lengths |

These results use the MACE+D3(BJ) potential. The exported endpoint was used as the starting geometry for the separate VASP optimization.

## Reproduce the calculation

The original environment used Python 3.12.10, ASE 3.29.0, MACE 0.3.17, PyTorch 2.15.0+cpu, torch-dftd 0.5.3, NumPy 2.5.5 and Matplotlib 3.11.2.

Download the [official MACE-MPA-0 medium checkpoint](https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model) and verify its SHA-256 checksum is `75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638`. Run the following commands from this directory after installing the dependencies.

```bash
python pre_relax.py --model /path/to/mace-mpa-0-medium.model --output POSCAR.reproduced
python results/analyze.py --model /path/to/mace-mpa-0-medium.model
```

The analysis command recomputes the audit for the two committed structures and writes the CSVs and PNG under `results/`. The checkpoint is available from the model release linked above.
