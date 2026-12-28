# Release notes for 0.1.0 (draft)

**This version is not released.** The page is prepared for the release and carries no date on purpose.

mofsift screens metal–organic frameworks from CIF files or building blocks. It checks the structures, calculates
descriptors with established programs, filters, and keeps for every value the method, the geometry, the unit and the
version behind it. A value that was not calculated stays empty, with the reason.

## What is in it

- **From Python**: `mofsift.screen`, `mofsift.load`, four example structures in the package ([python.md](python.md)).
- **From the command line**: the same pipeline from a YAML file ([cli.md](cli.md)).
- **Core**: reading CIF files, structural checks, periodic dimensionality, duplicates, composition, filters, provenance,
  and a bundle that can be validated and merged.
- **Optional**: assembly with PORMAKE, pore geometry with Zeo++ (pyzeo), GFN-xTB levels with tblite, relaxation with
  CHGNet.

## Experimental

They work and are tested; what they are worth for a decision is not established, and they may change without a major
version: synthetic-accessibility components, chemistry checks, linker strain, prediction, batch selection, campaigns, the
VASP interface. The MACE backend was never run with a model.

## Know before you use a number

- Passing the checks does not make a structure stable or synthesisable. A small gap is not conductivity.
- xTB gaps did not order the open-shell frameworks of our reference set by their DFT gap. No default filters on them.
- CHGNet foresaw none of the five frameworks that collapsed in DFT.
- Relaxing first brings bonds and cell volumes closer to DFT for Zn4O and paddlewheel nodes. For the Co4 clusters it made
  the volume and the limiting pore diameter worse.
- The reference set has 45 frameworks and six nodes with labels.

All of this with the numbers: [validation.md](validation.md), [limitations.md](limitations.md).

## Compatibility

- Python 3.11 to 3.13. The core is tested on Linux, Windows and macOS; the optional tools on Linux. pyzeo and tblite have
  no Windows builds.
- Not run by us: WSL, a Slurm job array, the Zeo++ `network` program, PORMAKE and CHGNet on Windows.
- Coming from an earlier commit: [migration.md](migration.md).

## Citation

C. H. Guerrero Navarro, M. Ghotbi, P. B. Balbuena, *mofsift: An open-source Python library for reproducible screening of
metal–organic frameworks*, with the version. The DOI is added when it exists. Please cite the programs behind the
descriptors you use as well.
