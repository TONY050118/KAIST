"""Audit the saved endpoints of the 61-step MACE slab pre-relaxation."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter
import numpy as np
from ase.neighborlist import neighbor_list


HERE = Path(__file__).resolve().parent
CHECKPOINTS = [(0, 1.40460), (10, 0.22811), (20, 0.17893), (30, 0.23238),
               (40, 0.26661), (50, 0.23595), (60, 0.10066), (61, 0.08988)]


def save_csv(name, header, rows):
    with (HERE / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def bonds(atoms):
    first, second, d = neighbor_list('ijd', atoms, 2.1)
    z1, z2 = atoms.numbers[first], atoms.numbers[second]
    return {(int(j + 1), int(i + 1), 'Si-O' if z2[k] == 14 else 'O-H'): float(d[k])
            for k, (i, j) in enumerate(zip(first, second))
            if z1[k] == 8 and ((z2[k] == 14 and d[k] < 2.0) or (z2[k] == 1 and d[k] < 1.25))}


def plot_data(height, displacement, fixed, elements):
    blue, green, red, muted = '#235a93', '#28796a', '#a83a32', '#6b7280'
    steps, forces = np.array(CHECKPOINTS).T
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.5), layout='constrained')
    fig.suptitle('MACE-MPA-0 + D3(BJ) pre-relaxation of hydroxylated silica', fontsize=14, weight='bold')
    left.set_title('A   Maximum force at logged steps', loc='left', fontsize=11, weight='bold')
    left.set_yscale('log')
    left.set_ylim(0.073, 1.7)
    left.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1.0, 1.5]))
    left.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    left.yaxis.set_minor_formatter(NullFormatter())
    left.axhline(0.1, color=muted, ls='--', lw=1, label='Pre-relaxation target')
    left.scatter(steps[:-1], forces[:-1], c=blue, s=39, marker='o',
                 label='Recorded every 10 BFGS steps', zorder=3)
    left.scatter(steps[-1], forces[-1], c=red, s=52, marker='D', label='Final step (61)', zorder=4)
    left.set(xlabel='BFGS step', ylabel='Maximum force on mobile atoms (eV/Å)')
    left.set_xlim(-3, 66)
    left.annotate('1.405', (0, forces[0]), xytext=(8, -4), textcoords='offset points', color=blue)
    left.annotate('0.090', (61, forces[-1]), xytext=(-40, -4), textcoords='offset points', color=red)
    left.legend(loc='upper right', frameon=False, fontsize=8)

    right.set_title('B   Atomic displacement between saved endpoints', loc='left', fontsize=11, weight='bold')
    for label, color, marker in [('Si', blue, 'o'), ('O', green, '^'), ('H', red, 'D')]:
        selected = (elements == label) & ~fixed
        right.scatter(height[selected], displacement[selected], c=color, marker=marker, s=23,
                      alpha=0.8, linewidths=0, label=label)
    right.scatter(height[fixed], displacement[fixed], facecolors='none', edgecolors=muted,
                  marker='s', s=22, linewidths=0.9, label='Fixed atoms')
    right.set(xlabel='Initial height above slab bottom (Å)', ylabel='Displacement magnitude (Å)')
    right.set_ylim(-0.03, 1.12 * displacement.max())
    right.legend(loc='upper left', ncols=2, frameon=False, fontsize=8)
    for axis in (left, right):
        axis.grid(axis='y', color='#e0e5eb', lw=0.7)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    fig.savefig(HERE / 'mace_pre_relaxation.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Local MACE-MPA-0 medium checkpoint')
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f'Checkpoint not found: {args.model}')

    import torch
    from ase.io import read
    from mace.calculators import mace_mp

    original = read(HERE.parent / 'POSCAR.initial', format='vasp')
    relaxed = read(HERE.parent / 'POSCAR.mace', format='vasp')
    np.testing.assert_array_equal(original.numbers, relaxed.numbers)
    np.testing.assert_allclose(original.cell, relaxed.cell)
    fixed = np.zeros(len(original), dtype=bool)
    fixed[original.constraints[0].index] = True
    np.testing.assert_array_equal(np.flatnonzero(fixed), relaxed.constraints[0].index)
    delta = relaxed.positions - original.positions
    displacement = np.linalg.norm(delta, axis=1)
    np.testing.assert_allclose(displacement[fixed], 0, atol=1e-10)
    elements = np.array(original.get_chemical_symbols())

    torch.set_num_threads(4)
    calculator = mace_mp(model=str(args.model), dispersion=True, device='cpu', default_dtype='float64')
    energies = []
    forces = []
    for slab in (original, relaxed):
        slab.calc = calculator
        energies.append(slab.get_potential_energy())
        forces.append(slab.get_forces(apply_constraint=False))
    magnitudes = np.linalg.norm(forces, axis=2)
    max_mobile = magnitudes[:, ~fixed].max(axis=1)
    np.testing.assert_allclose(max_mobile, [CHECKPOINTS[0][1], CHECKPOINTS[-1][1]], atol=0.00002)
    rms_mobile = np.sqrt(np.mean(magnitudes[:, ~fixed] ** 2, axis=1))
    initial_bonds, final_bonds = bonds(original), bonds(relaxed)
    assert initial_bonds.keys() == final_bonds.keys()

    rows = [('MACE+D3 total potential energy per cell', 'eV', *energies),
            ('Maximum force on mobile atoms', 'eV/angstrom', *max_mobile),
            ('RMS force magnitude on mobile atoms', 'eV/angstrom', *rms_mobile),
            ('Maximum raw force on fixed atoms', 'eV/angstrom', *magnitudes[:, fixed].max(axis=1)),
            ('RMS displacement of mobile atoms', 'angstrom', 0, np.sqrt(np.mean(displacement[~fixed]**2))),
            ('Maximum displacement of any atom', 'angstrom', 0, displacement.max())]
    for name in ('Si-O', 'O-H'):
        initial = [value for key, value in initial_bonds.items() if key[2] == name]
        final = [value for key, value in final_bonds.items() if key[2] == name]
        rows.extend([(f'{name} pair count', 'pairs', len(initial), len(final)),
                     (f'{name} length minimum', 'angstrom', min(initial), min(final)),
                     (f'{name} length maximum', 'angstrom', max(initial), max(final))])
    save_csv('endpoint_summary.csv', ('metric', 'unit', 'initial', 'pre_relaxed'), rows)
    save_csv('logged_steps.csv', ('BFGS_step', 'logged_max_force_on_mobile_eV_per_A'), CHECKPOINTS)
    save_csv('bond_lengths.csv', ('atom_1', 'atom_2', 'bond', 'initial_A', 'pre_relaxed_A'),
             [(*key, initial_bonds[key], final_bonds[key]) for key in sorted(initial_bonds)])
    header = ['POSCAR_atom_index', 'element', 'fixed']
    header += [f'{axis}_{state}_A' for state in ('initial', 'pre_relaxed') for axis in 'xyz']
    header += ['displacement_A'] + [f'raw_F{axis}_{state}_eV_per_A' for state in ('initial', 'pre_relaxed') for axis in 'xyz']
    save_csv('per_atom.csv', header,
             [(i + 1, elements[i], bool(fixed[i]), *original.positions[i], *relaxed.positions[i],
               displacement[i], *forces[0][i], *forces[1][i]) for i in range(len(original))])
    plot_data(original.positions[:, 2] - original.positions[:, 2].min(), displacement, fixed, elements)
    for row in rows:
        print(*row, sep=' | ')
    largest = np.argmax(displacement)
    print(f'Largest displacement: atom {largest + 1} {elements[largest]}, {displacement[largest]:.8f} A')
    print(f'Energy change per cell: {energies[1] - energies[0]:.8f} eV')


if __name__ == '__main__':
    main()
