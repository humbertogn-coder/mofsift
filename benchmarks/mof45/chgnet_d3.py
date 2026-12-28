"""CHGNet with the D3(BJ) dispersion correction, as a calculator for ``describe.relax``.

    relax="chgnet_d3:make"        # with this folder on PYTHONPATH; needs chgnet and dftd3

CHGNet learned from PBE and PBE+U calculations without a dispersion correction; the DFT of the
reference study is PBE-D3(BJ) (IVDW = 12). The sum adds the missing term, with the parameters
published for PBE and no fit. It is an untrained baseline that any fine-tuned model has to beat.
"""

from __future__ import annotations


def make():
    from ase.calculators.mixing import SumCalculator
    from chgnet.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator
    from dftd3.ase import DFTD3

    model = CHGNet.load(verbose=False, use_device="cpu")
    calculator = SumCalculator(
        [CHGNetCalculator(model=model, use_device="cpu"), DFTD3(method="PBE", damping="d3bj")]
    )
    calculator.supported_elements = tuple(_symbols())
    return calculator


def _symbols():
    from ase.data import chemical_symbols

    return chemical_symbols[1:95]
