"""HEP-JEPA2: pretrained jet encoders and fine-tuned taggers.

    import hepjepa2
    model = hepjepa2.load("hepjepa2-D")                       # a frozen pretrained encoder
    feats, mask = hepjepa2.make_inputs(p4, particle_features)  # numpy, see hepjepa2.features
    x = model.embed(torch.from_numpy(feats), torch.from_numpy(mask))   # (n_jets, 8 * 256) jet features
"""
from .features import JETCLASS_LABELS, make_inputs, read_jetclass
from .hub import list_models, load
from .model import Config, HepJepa2, HepJepa2Tagger, pair_features, pool_blocks

__version__ = "0.1.0"
__all__ = ["load", "list_models", "make_inputs", "read_jetclass", "JETCLASS_LABELS", "HepJepa2", "HepJepa2Tagger",
           "Config", "pair_features", "pool_blocks"]
