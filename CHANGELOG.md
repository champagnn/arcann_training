# Changelog

## v2.0.0 (2026-12-16)

### Feat

- **exploration**: support symmetrix PolarMACE pair style
- populate PolarMACE fields from the labeling step
- add PolarMACE dataset support (charge, total_spin, external_field)
- implement initial version of independent rerun
- implement initial version of independent rerun
- add command arcann
- mace finetuning possible
- run MACE model conversion in train/compress phase
- add verif for E0 in yaml
- all training ready and tested for mace
- check for mace training
- training prepare and launch are ready
- examples for training
- new functions for dataset
- **deps**: add symmetrix optional dependency group
- dataensemble for extxyz is ready and tested
- incorporate extxyz conversion
- add MACE to exploration:deviate
- add MACE to exploration:check
- add MACE to exploration:prepare
- **train**: add basic mace handling in train/prep
- possibility to label with cp2k in only one step
- dataset in included in the extract of labeling
- prepare is linter-problem free (not saying it's working)
- def datasets and initialisation works
- add initial version of LAMMPSInputHandler
- add MACE to exploration:launch
- use nnp_program in already existing exp:prepare
- **init**: add mace to initialization step

### Fix

- **cli**: exit with a non-zero code when a phase fails
- **exploration**: address review of PolarMACE pair_style support
- carry over PolarMACE charge/total_spin from the previous labeling iteration
- auto-detect polar_mace from the MACE config instead of a manual flag
- freeze + pt/v3
- type map should be included not necessary equal (bug for dpa4)
- dp3 lr type handling
- del bug
- some little typos
- update job file
- an extract bug i'm pretty sure i already fixed
- abort label check after every system is processed
- walltime for mace
- exclude PLUMED/thermostat forces from MACE model deviation
- calculate norm of the deviation, not deviation of the norm
- raise error when train/compress can't find MACE style
- transition extxyz -> set.000
- correct filename in check_compress for libtorch LAMMPS fix
- guarantee that the energy array is flat
- **dataset**: correct energy info in to_extxyz
- convert generator expressions to lists for mace version discovery
- add line after mace_dump_0 print
- use lowercase in LAMMPSPair on py3.10
- version > 3.0
- is_compressed flag in control file
- we should not abort?
- unify and clean version handling
- some bugs in training
- **train**: make foundation_model setting optional
- little bugs
- a two_step pb
- extra dataset and version mngmt
- correct step in mace model deviation
- remove dump mace forces file when DeepMD is used
- support both chemical-symbols and atomic-numbers in symmetrix_extract_mace
- check for convertion in check_compress
- unblock train/increment to allow automatic conversion when possible
- missing pieces related to emmanuel comments
- if we skip freeze and compress for mace, still validated
- remove double skip from extract
- deviate on force magnitudes
- correct end_row_number calculation for MACE
- correct input handler output to file
- correct path to model deviation file
- update dumps for ASE compatibility
- update dump file names to include system
- remove model_deviation_filename from deletions
- correct cell and dump fixes position
- allow different pair_style per system
- use correct regex to identify fix plumed
- get elements from 'properties'
- use correct MACE model name
- improve 'write_restart' validation in LAMMPS input handler
- ensure 'write_restart' is present in LAMMPS input files
- raise error when pair_style diverge from nnp_program
- include system identifier in LAMMPS force dumps
- virial naming
- typos
- rename the energy and forces with mace convention
- wannier is not in extxyz and virial is 3x3
- some bugs
- get correct cell from disturbed systems
- read correct xyz disturbed file
- resolve StrEnum error of py3.10
- sort lmp dumps by id
- add atom_modify in lammps rerun
- use correct model path
- mliap model needs cuequivariance to be converted
- enforce training before first exploration phase
- last typos and pbs with extract, it's working now
- training-prepare is tested and working
- initialisation-start is tested and working
- **test**: solve chdir context manager for 3.10
- **test**: solves 3.13 Path context manager problem
- limit python < 3.13, as it breaks tests
- disable arcann command

### Refactor

- correct exception handling in lab/launch
- avoid double model conversion
- make exp:clean compliant with ruff rules
- make exp:extract compliant with ruff rules
- use list comprehensions and correct None check
- add wraps to error decorator
- simplify plumed input handling
- use safe_load of yaml files

## v1.0.0 (2026-11-18)

## v1.0.0-beta1 (2024-01-17)

## v0.9.0-beta (2022-11-30)

## v0.8.0-beta (2022-10-21)
