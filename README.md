# Combinatorial Branch-and-Bound for Uncapacitated Facility Location Problems under Customer Preferences

This README has the following sections:

- [Getting started](#getting-started): how to set up the virtual environment and run the example
- [Repository structure](#repository-structure): what each folder and file contains
- [Instance format](#instance-format): how the `.csv` files in `instances/` are structured
- [Naming differences between thesis and code](#naming-differences-between-thesis-and-code): terms of the thesis that have a different name in the code
- [Tuning experiments](#tuning-experiments): what each experiment in `src/tuning/` compares

## Getting started

The code was developed with Python 3.12.3. The following commands create a virtual environment in the root folder of the repository and install the required packages:

```
python3 -m venv venv
source venv/bin/activate
pip install numpy==1.26.4 scipy==1.13.1 gurobipy==13.0.0
```

On Windows, the environment is activated with `venv\Scripts\activate` instead.

`src/example.py` is a good starting point. It loads an instance, solves it with both of our BnBs and compares the results with Gurobi. All scripts are run as modules from `src/`:

```
cd src
python -m example
```

Gurobi additionally requires a license that is not included in this repository. If no license is available, leave out Gurobi by removing steps 4 and 5 from `src/example.py`. Both of our BnBs run the example without a license.

## Repository structure

```
source_code/
├── src/                                        the code
│   ├── example.py                              loads an instance, runs both BnBs and Gurobi on it
│   ├── core/                                   problem model, bounds, solvers
│   │   ├── uflpp.py                            UFLPP + Solution, instance loading, caches
│   │   ├── fixations.py                        class representing a node's fixations
│   │   ├── combinatorial_LR.py                 Lagrangian relaxation, subgradient and volume algorithm
│   │   ├── donation_dual.py                    donation dual ascent
│   │   ├── bnb.py                              base classes (tree and node) of lr_bnb and dd_bnb
│   │   ├── lr_bnb.py                           BnB with the Lagrangian relaxation bound
│   │   ├── dd_bnb.py                           BnB with the donation dual bound
│   │   ├── hp_bnb.py                           BnB of Hanjoul and Peeters
│   │   ├── heuristics.py                       greedy / stingy interchange, local search, VNS
│   │   ├── mip_solver.py                       UFLPP, UFLP, LPR solvers based on gurobipy
│   │   └── timed_logger.py                     class for logging data during BnB runs
│   ├── generator/                              builds the instances in instances/
│   │   ├── file_conversion.py                  converts original_data/, generates hanjoul_peeters/
│   │   ├── rojeski_revelle_instance.py         generator for hanjoul_peeters/group_2
│   │   ├── toregas_et_al_instance.py           generator for hanjoul_peeters/group_3
│   │   └── tuning_instances.py                 generates tuning/
│   ├── tuning/                                 parameter experiments, UFLP/UFLPP comparison (see below)
│   │   ├── helper.py                           shared paths, instance loading, plot tables
│   │   ├── *_experiment.py                     runs an experiment, writes raw logs
│   │   └── *_summarizer.py                     turns the raw logs into csv tables
│   └── study/                                  computational study
│       ├── computational_study.py              runs one solver on one instance
│       └── computational_study_summarizer.py   turns the json logs into csv tables
├── instances/                                  instances, all .csv files share one format (see below)
│   ├── or_library/                             Beasley's instances, 15 instances
│   ├── avella_boccia/                          data_set_{300,500,700,1000}, 20 instances each
│   ├── hanjoul_peeters/                        group_{1,2,3}
│   ├── tuning/                                 instances for the experiments in src/tuning/
│   └── original_data/                          source files of or_library/ and avella_boccia/
├── results/                                    results of the tuning experiments and the study
│   ├── study/                                  json logs per solver and the summary tables
│   └── tuning/                                 one folder per experiment
└── logs/                                       default folder for bnb logs
```

## Instance format

Every instance is a comma-separated `.csv` file without a header. Only the source files in `instances/original_data/` have different formats. The rows of the file have the following order:

1. The first row contains the number of facilities.
2. The second row contains the number of customers.
3. The third row contains the opening costs, with one entry per facility.
4. The next rows contain the assignment costs. There is one row per customer, with one entry per facility.
5. The remaining rows contain the preferences. There is again one row per customer, which lists the facilities from most to least preferred.

Facilities and customers are numbered from 0 in the order of their columns and rows. A preference row lists the indices of the facilities, not their ranks, and has to contain every facility exactly once.

The following example has three facilities and two customers:

```
3
2
100,80,120
10,25,40
30,15,20
1,0,2
2,1,0
```

Opening facility 1 costs 80 and assigning customer 0 to it costs 25. The second to last row states that customer 0 prefers facility 1 the most, followed by facilities 0 and 2.

## Naming differences between thesis and code

Some terms of the thesis have a different name in the code:

| Thesis                                                   | Code                             |
| ---                                                      | ---                              |
| assignment cost $c_{ij}$                                 | `serve_costs`                    |
| perturbation                                             | `shake`                          |
| reduced cost $\rho_{ij}$                                 | `other_costs`                    |
| reduced cost $P_j$                                       | `j_cost_potentials`, `open_lift` |
| step size $\sigma^t$ in the subgradient optimization     | `alpha`                          |
| step parameter $\beta$ in the volume algorithm           | `f_init`, `current_f`            |
| budget $v_i$                                             | `claims`                         |
| breakpoint $\hat{c}_{ij}$                                | `effective_costs`                |
| offer $(v_i - \hat{c}_{ij})^+$                           | `charges`                        |
| slack $s_j$                                              | `slacks`, `open_lift`            |
| sweep                                                    | wave (`wave_moved`)              |
| preference list of a customer at a node                  | window (`window_facilities`)     |
| most preferred facility fixed open $a_i$                 | anchor (`anchor_facilities`)     |
| total budget of the customers with favorite facility $j$ | `claim_mass`                     |

As in the thesis, `i` always stands for a customer and `j` for a facility in `src/core/`. Loops over anything else, such as the iterations of the volume algorithm, therefore usually use `k` as the index instead of `i`.

## Tuning experiments

Every experiment in `src/tuning/` consists of `<name>_experiment.py` and `<name>_summarizer.py`. All of them are from Section 7.2, except `gurobi_uflpp_vs_uflp`, which is from Section 3.2.

| Name                   | Compares                                                                      |
| ---                    | ---                                                                           |
| `gurobi_uflpp_vs_uflp` | Gurobi on the UFLPP and on the UFLP                                           |
| `root_ub_heuristics`   | upper bound heuristics at the root node                                       |
| `compare_lr_solvers`   | subgradient optimization and volume algorithm, initial multipliers, step size |
| `va_child_budget`      | iteration limits of the volume algorithm at the child nodes                   |
| `child_ub_heuristics`  | upper bound heuristics at the child nodes                                     |
| `pseudocost_init`      | pseudocost branching with and without strong branching initialization         |
| `dd_warm_start`        | donation dual ascent with and without warm start                              |
| `dd_visit_order`       | orders in which the donation dual ascent visits the customers                 |
| `numpy_threshold`      | scalar and numpy version of the donation dual ascent by window size           |
