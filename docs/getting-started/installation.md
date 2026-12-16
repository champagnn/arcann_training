# ArcaNN Installation Guide

## Installation on Machines with Internet Access

ArcaNN is published on [PyPI](https://pypi.org/project/arcann_training/) as a standard Python package: its dependencies (`ase`, `numpy`, `pyyaml`, ...) are installed automatically by `pip`, so no separate Conda environment file is needed.

- **(Recommended) Create an Isolated Python Environment:**

ArcaNN requires Python `>= 3.10` (see [Requirements](requirements.md)). Any isolation tool works — Conda, `venv`, or [`uv`](https://docs.astral.sh/uv/) — for example:

```bash
conda create --name <ENVNAME> python=3.10
conda activate <ENVNAME>
```

- **Install the Package:**

```bash
pip install arcann_training
```

This resolves and installs all required dependencies automatically, and puts the `arcann` command on your `PATH`. All the examples in this documentation use it.

- **Verify the Installation:**
To ensure that `ArcaNN` has been installed correctly, run the following commands:

```bash
arcann --version
arcann --help
```

The first prints the installed version, the second the basic usage message of the code.

- **Get the Example Files:**

The template input files and `Slurm` job scripts (see [GitHub Repository Structure](../index.md#github-repository-structure)) are not part of the package. Download them from the [`examples/`](https://github.com/champagnn/arcann_training/tree/main/examples) folder of the [repository](https://github.com/champagnn/arcann_training) (or from the source archive of a release on GitHub or [Zenodo](https://doi.org/10.5281/zenodo.25302371)). It is recommended to keep them on any computer used for preparing, running, or analyzing the iterative training process.

### Installing from Source

To install the development version, or a modified copy of the code, clone or download the [repository](https://github.com/champagnn/arcann_training) (green `Code` button), navigate to its main folder and run:

```bash
pip install .
```

You can also install it in "editable" mode:

```bash
pip install -e .
```

This method allows any modifications to the source files to take effect immediately during program execution. It is only recommended if you plan to modify the source files and requires you to keep the repository folder on your machine. If you're developing ArcaNN itself rather than just running it, see [Contributions](../contributions/contributions.md) for the `uv`-based setup used in CI instead.

## Installing MACE Support

The base install above install the basics for what DeePMD-kit and MACE needs. There are optional MACE extras: whether you need them at all, and in which environment, depends on how MACE models get converted to their LAMMPS-ready format (see below). If you plan to set `nnp_program` to `"mace"` (see [Initialization](../usage/initialization.md)) and do end up needing them, install the extra dependencies that match the LAMMPS `pair_style` you will use for exploration (see [Requirements](requirements.md)) with one of:

```bash
# pair_style mace
pip install "arcann_training[mace]"

# pair_style mliap (adds cuequivariance-torch)
pip install "arcann_training[mace-mliap]"

# pair_style symmetrix/mace (symmetrix is not on PyPI: installed from its repository)
pip install "arcann_training[mace]" "symmetrix @ git+https://github.com/wcwitt/symmetrix.git@main#subdirectory=symmetrix"
```

(If you installed from source, use `".[mace]"` or `".[mace-mliap]"` from the repository folder instead.)

(For `symmetrix`, `pip`'s `--config-settings` flag can also be passed through if your build needs it.) Each extra pulls in `mace-torch` plus whatever additional package that `pair_style` requires. symmetrix is not an extra because it is not published on PyPI, and PyPI does not allow packages to depend on a git repository.

**PolarMACE with `pair_style symmetrix/mace/polar`** (experimental, see [Exploration](../usage/exploration.md#polarmace-experimental)) needs two more packages to convert the model, which no extra can install because PyPI does not allow git dependencies:

```bash
pip install "mace-torch>=0.3.16"
pip install "git+https://github.com/WillBaldwin0/graph_electrostatics@66ef875"
```

**Where you need this installed** depends on how MACE models get converted to their LAMMPS-ready format:

- If you run the `training compress` phase every iteration (recommended, and the default expectation — see [Training](../usage/training.md)), the conversion happens inside the submitted `Slurm` job, so you **do not** need these extras.
- If you skip `training compress`, the conversion happens wherever you run `exploration prepare`, for which you **do need** to have the matching extra installed. ArcaNN will otherwise warn you and ask you to run `training compress` instead.

## Installation on Machines without Internet Access

If your machine does not have access to the internet, download ArcaNN and its dependencies on a machine that does, then transfer them over:

- **Download the Packages:**

On a machine with internet access, download the wheels for ArcaNN and all its dependencies into a local folder (use `"arcann_training[mace]"` or `"arcann_training[mace-mliap]"` if you also need [MACE support](#installing-mace-support); for symmetrix, also add `"symmetrix @ git+https://github.com/wcwitt/symmetrix.git@main#subdirectory=symmetrix"` to the command, which downloads its source to build on the offline machine):

```bash
pip download arcann_training -d arcann_offline_packages
```

`pip download` picks the wheels for the machine it runs on: run it with the same Python version and operating system as the offline machine (or pass `--python-version` and `--platform`).

- **Transfer Files to the Offline Machine:**

Use rsync to transfer the downloaded packages, and the [example files](#installation-on-machines-with-internet-access) you need, to your offline machine:

```bash
rsync -rvu arcann_offline_packages USER@WORKMACHINE:/PATH/TO/INSTALLATION/FOLDER/.
```

- **Install ArcaNN on the Offline Machine:**

On your offline machine, install ArcaNN and its dependencies directly from the downloaded folder, without contacting any package index:

```bash
pip install --no-index --find-links=/PATH/TO/INSTALLATION/FOLDER/arcann_offline_packages arcann_training
```

To install a copy of the repository instead (for example a modified one), run `pip download ./arcann_training -d arcann_offline_packages` on the online machine, transfer the repository folder too, and install it with `pip install --no-index --find-links=/PATH/TO/INSTALLATION/FOLDER/arcann_offline_packages ./arcann_training`.
