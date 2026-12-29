# ChrysalisIsh: angular-momentum bounds for planetary rings

Bounds on the ring mass that a cloud of tidal debris can deliver, soft-sphere simulations of the tidal passages and Monte Carlo collision cascades.

Units in all files: planetary equatorial radius (60,268 km), planetary mass, tau = 2402.3 s. Debris masses are shares of the initial body.

Repository: https://github.com/mhmtbygn/ChrysalisIsh

## Installation

Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, Numba 0.68.1 and GCC 13.3.0 were used on Linux.

    pip install -r requirements.txt        # or: conda env create -f environment.yml

## Use

    python run_all.py                      # compile, test the bounds, redo tables and figures from stored results
    python run_all.py --cascades           # also repeat the collision cascades
    python run_all.py --granular           # also repeat all granular passages (several hours on four cores)
    python reproduce_tables.py
    python reproduce_figures.py [fig3 ...]

`run_all.py` without options, `reproduce_tables.py` and `reproduce_figures.py` need the folder `results/`, which is distributed with the data archive and not with the code repository. In a code-only tree, `run_all.py` compiles the solver and runs the tests.

## Code

- `code/rubble.c`, `code/pot.c`: self-gravitating soft-sphere solver (tree with quadrupoles) and pair potential.
- `code/driver.py`: preparation of bodies, passages, grouping, classification by osculating elements and repeated encounters. Scratch files go to the folder in `RING_SCRATCH`, by default `/tmp`.
- `code/campaign.py`: list of all granular passages. `RING_PROCS` sets the number of processes.
- `code/theorem.py`: maximum feasible and minimum guaranteed ring mass, momentum-sharing cascades and true merging of parcels. `code/theorem_tests.py`: random tests and edge cases.
- `code/cascades.py`: cascades for all values of the retained relative speed, with bootstrap intervals, the realized numbers of collisions and the sensitivity tests. With `--extended`: longer runs with rate-weighted pairs and cascades of three independent preparations.
- `code/population.py`: debris populations read from the stored parcels.
- `code/grammar.py`: debris letters, composition rule, transition tables and words.
- `code/ensemble.py`: independent restricted three-body calculation. `code/secular.py`: share of systems in the secular window.
- `code/reproduce_tables.py`, `code/figures.py`, `code/figure_style.py`: tables and figures from the stored results.

## Results (archive only)

- `results/granular_runs.csv`, `results/granular_runs.jsonl`: all passages, one row per passage.
- `results/parcels`: remnant and debris parcels. Columns of `P`: mass, x, y, z, vx, vy, vz, group (0 = remnant, -1 = single sphere), number of spheres, core share.
- `results/cascades.csv`, `results/cascade_sensitivity.csv`, `results/cascade_convergence.csv`, `results/cascade_preparations.csv`, `results/transitions.csv`, `results/grammar.json`: collision cascades and transition tables.
- `results/knowledge_graph.csv`: subject, relation, object, value, condition and source of every relation between the debris states.
- `results/tables`, `results/values.json`: tables and summary values, written by `reproduce_tables.py`.
- `results/theorem_tests.json`, `results/ensemble_check.json`, `results/window_seeds.json`: tests and independent checks.
- `results/threshold_alphabet`: transition and word tables of an earlier, threshold-based description of inbound trajectories. They are exploratory.

## Limits

The trajectories of the original 1,280-orbit ensemble, the original low-resolution survey and the original secular integrations are not included. Only their published summary values and the independent checks above are available.
Repeated granular bodies are new random realizations when the scratch folder is empty; they agree with the stored passages within the scatter among preparations.

## Licence

MIT, see `LICENSE`. Citation data are in `CITATION.cff`.
