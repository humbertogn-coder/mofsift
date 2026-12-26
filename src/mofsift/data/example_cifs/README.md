# Example structures

Four small CIF files for the first steps with mofsift. They were written by
`scripts/make_example_data.py` of the repository and by nothing else.

| File | What it is |
|---|---|
| `zn4o_bdc.cif` | Zn4O node, benzene-1,4-dicarboxylate linker, `pcu` net |
| `zn4o_bdc_nh2.cif` | the same with 2-aminobenzene-1,4-dicarboxylate, a linker given as SMILES |
| `zn4o_bpdc.cif` | the same with biphenyl-4,4'-dicarboxylate |
| `damaged_zn4o_bdc.cif` | the first file with one carbon atom pushed onto its neighbour, on purpose |

`expected.csv` holds the results of these files, with the versions that gave them.

The first three are **hypothetical structures assembled by PORMAKE 0.2.3** (S. Lee et al., MIT
licence) from its own building blocks and one linker embedded by RDKit. They are not measured crystal
structures, were not relaxed, and were taken from no structure database. They may be used and
redistributed under the MIT licence of mofsift.
