
from .modulator import (
    BlockWiseMLPModulatorSimple,
    ModulatorMLP,
    ModulatorMLP_sigmoid,
    ModulatorTransformer,
    Modulator_Alpha,
    Modulator_AlphaGated,
    Modulator_GatedTanh,
)

MLPModulator = ModulatorMLP
SigmoidMLPModulator = ModulatorMLP_sigmoid
AlphaModulator = Modulator_Alpha
GatedAlphaModulator = Modulator_AlphaGated
GatedTanhModulator = Modulator_GatedTanh
TransformerModulator = ModulatorTransformer


MODULATOR_NAME_TO_CLASS = {
    "MLPModulator": MLPModulator,
    "SigmoidMLPModulator": SigmoidMLPModulator,
    "AlphaModulator": AlphaModulator,
    "GatedAlphaModulator": GatedAlphaModulator,
    "GatedTanhModulator": GatedTanhModulator,
    "TransformerModulator": TransformerModulator,
    "ModulatorMLP": ModulatorMLP,
    "ModulatorMLP_sigmoid": ModulatorMLP_sigmoid,
    "ModulatorTransformer": ModulatorTransformer,
    "Modulator_Alpha": Modulator_Alpha,
    "Modulator_AlphaGated": Modulator_AlphaGated,
    "Modulator_GatedTanh": Modulator_GatedTanh,
}
