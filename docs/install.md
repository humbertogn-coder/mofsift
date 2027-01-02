# Installing mofsift and its tools

mofsift needs Python 3.11, 3.12 or 3.13. **There is no release on PyPI yet**: install from a clone.

```bash
git clone https://github.com/humbertogn-coder/mofsift.git
cd mofsift
python -m venv .venv
source .venv/bin/activate          # Linux, macOS, WSL
python -m pip install .
mofsift --version
```

In Windows PowerShell the fourth line is `.\.venv\Scripts\Activate.ps1`. If PowerShell refuses to run scripts, use
the Python of the environment directly: `.\.venv\Scripts\python.exe -m pip install .`

To repeat somebody's work, install the commit they used: `git checkout COMMIT` before the `pip` line. To change
mofsift itself, `python -m pip install -e ".[dev]"`.

| What | Package | Linux / macOS | Windows |
|---|---|---|---|
| Core (config, QC, SMILES linkers, composition) | `mofsift` | pip | pip |
| Structure assembly | PORMAKE (`mofsift[generate]`) | pip | pip (not run by us on Windows) |
| Pore geometry | pyzeo (`mofsift[zeo]`) | pip | no Windows build: use WSL or a cluster |
| xTB | tblite (`mofsift[xtb]`) | pip | no Windows build on PyPI: use WSL or a cluster |
| Pre-relaxation (optional, off by default) | chgnet (`mofsift[relax]`) | pip; brings PyTorch, several GB | pip (not run by us on Windows) |

What was run where: the core on Linux, Windows and macOS; every optional tool on Linux only
([validation.md](validation.md#tests)). The macOS builds of the optional tools exist and were not run by us.

`mofsift doctor` shows what is installed and, with a config, which stages will run.

## What each extra installs

| Extra: `pip install ".[...]"` in the clone | Installs | Size of the packages | Needs a binary or weights | Runs on the CPU | Windows |
|---|---|---|---|---|---|
| (nothing) | numpy, pandas, scipy, ASE, pymatgen, RDKit, pydantic, typer | about 0.6 GB | no | yes | yes |
| `generate` | PORMAKE, and jax through it | +0.4 GB | no: topologies and blocks are in the package | yes | pip; not tested by us |
| `zeo` | pyzeo, which contains Zeo++ | +50 MB | no; the separate `network` binary is an alternative | yes | no build |
| `xtb` | tblite, which contains the GFN-xTB methods | +20 MB | no; the `xtb` program is not used | yes | no build on PyPI |
| `relax` | chgnet and PyTorch | +1.5 GB (PyTorch for the CPU) to +5 GB (with CUDA) | no: the CHGNet weights are in the package (5 MB each) | yes, the only device used | pip; not tested by us |
| `ml` | scikit-learn | +50 MB | no; you train the model with your own table | yes | yes |
| `parquet` | pyarrow | +190 MB | no | yes | yes |
| `dft` | nothing more | 0 | VASP and its POTCAR files, which are licensed and which mofsift neither installs nor ships | writing inputs and reading outputs, yes | yes |
| `all` | `generate`, `zeo`, `xtb`, `ml`, `parquet` | | as above | yes | without `zeo` and `xtb` |

**PORMAKE below 1.0.** Version 1.0.0 builds some nets on several cells, and mofsift then says that the formula differs from the
sum of the building blocks. The extra asks for an earlier version. If you installed PORMAKE yourself:
`python -m pip install "pormake>=0.2.3,<1"`.

Not an extra: **MACE**. It needs mace-torch, a PyTorch that it supports, and a model file you choose; see
[relax.md](relax.md#mace). mofsift downloads no weights unless the config says so.

PyTorch for the CPU only, much smaller on Linux: install it first with
`pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `python -m pip install ".[relax]"`.

**First check of any installation.** With the core it takes a few seconds (4 s on two cores of a Linux machine, Python 3.12);
with pyzeo and tblite it also calculates pores and xTB (20 s there). The installation itself takes longer, by the network:

```bash
mofsift example demo
mofsift run demo/example.yaml
```

## Linux, macOS, WSL

```bash
python -m venv ~/venvs/mofsift && source ~/venvs/mofsift/bin/activate
pip install -e ".[all]"        # from the repository folder
mofsift doctor
```

`all` does not include the pre-relaxation, because chgnet brings PyTorch. Add it when you want
it ([relax.md](relax.md)): `pip install -e ".[all,relax]"`.

With conda: `conda env create -f environment.yml`.

## Windows

Two ways, which can be combined.

**Natively**, for everything except pore geometry and xTB:

```
conda create -n mofsift python=3.12
conda activate mofsift
pip install -e ".[generate]"
mofsift doctor
```

Runs on Windows skip `describe.geometry` and `describe.xtb` and say so. They still use results
that were computed elsewhere: copy the `work/` folder from the cluster and run
`mofsift describe config.yaml`.

**Under WSL** (Windows Subsystem for Linux), for the complete pipeline on the same computer:

1. In an administrator PowerShell: `wsl --install -d Ubuntu-24.04`, then restart. Windows 11, or Windows 10
   from version 2004. Virtualisation has to be on in the BIOS.
2. Open "Ubuntu", choose a user name and a password, and install Python and git:
   `sudo apt update && sudo apt install -y python3-venv git`.
3. Work inside the Linux file system, for example `~/mofsift_work`. Folders under `/mnt/c` work and are
   several times slower for many small files.

   ```bash
   python3 -m venv ~/venvs/mofsift && source ~/venvs/mofsift/bin/activate
   git clone https://github.com/humbertogn-coder/mofsift && pip install -e "./mofsift[all]"
   mofsift doctor                              # pyzeo and tblite must say ok
   mofsift example ~/mofsift_work/demo && mofsift run ~/mofsift_work/demo/example.yaml
   ```

4. Your Windows files are under `/mnt/c/Users/<name>/`; `explorer.exe .` opens the current folder in Windows.

WSL gets half of the memory of the computer by default; raise it in `%UserProfile%\.wslconfig` (section
`[wsl2]`, key `memory=12GB`) when a large xTB calculation ends with the category `memory_error`. These
steps are those of an ordinary Ubuntu; **we have not run mofsift under WSL ourselves**.

## A Slurm cluster

0. When step 2 is done, test the installation with a small job (two cores, 15 minutes at most):
   `sbatch --account=YOUR_ACCOUNT examples/slurm/smoke_test.slurm`, with `MOFSIFT_ENV` set to the environment.
   The script also runs without Slurm, which is how it was tested; it has not been submitted by us.
1. Load a Python module (3.11 to 3.13) or use conda; `module spider Python` lists what the cluster
   has.
2. Create an environment in your home or scratch space and install as on Linux:
   `pip install -e ".[all]"`.
3. Run `mofsift doctor config.yaml` on a login node: all stages should say `run`.
4. Generate and check on the login node (seconds to minutes), then submit the slow part as a job
   array: see [describe.md](describe.md#on-a-cluster) and
   [`examples/slurm/describe_array.slurm`](../examples/slurm/describe_array.slurm).

tblite uses OpenMP threads: give each task a few cores and set `OMP_NUM_THREADS` to that number.
Zeo++ uses one core.

### Grace (TAMU HPRC)

Once, on a login node:

```bash
module purge
module load GCCcore/13.2.0
module load Python/3.11.5
python -m venv /scratch/user/$USER/mofsift_env
source /scratch/user/$USER/mofsift_env/bin/activate
pip install --upgrade pip
cd /scratch/user/$USER
git clone https://github.com/humbertogn-coder/mofsift.git
pip install -e "mofsift[all]"
mofsift doctor
```

`mofsift doctor` must list pormake, pyzeo and tblite as `ok`. The pyzeo and tblite wheels need
glibc 2.28 or newer; if pip reports that no matching distribution exists, the system is older
than that and the two tools have to come from conda instead.

Each time:

```bash
cd /scratch/user/$USER/my_project            # the folder with config.yaml
module purge; module load GCCcore/13.2.0 Python/3.11.5
source /scratch/user/$USER/mofsift_env/bin/activate
mofsift generate config.yaml && mofsift qc config.yaml
sbatch --account=YOUR_ACCOUNT --array=1-20 /scratch/user/$USER/mofsift/examples/slurm/grace_describe_array.slurm
# when the array has finished:
mofsift describe config.yaml
```

The template asks for the `medium` partition (24 h), one task with 8 cores and 32 GB. Choose the
number of blocks so that one block finishes well inside the time limit: the output of each task
shows how long each structure took. A task that is cut off loses nothing that it finished;
submit the same array again and only the missing structures are computed.

## The Zeo++ binary instead of pyzeo

Set `describe.geometry.tool: zeopp` to use the `network` executable
(`conda install -c conda-forge zeopp-lsmo`); give its path under `tools.zeopp` if it is not on
`PATH`. This backend is tested against a stand-in executable only, not yet against the real
binary.
