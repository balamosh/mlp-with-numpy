from easydict import EasyDict

from utils.enums import WeightsInitType, LayerType

model_cfg = EasyDict()

# Layers configuration
model_cfg.layers = [
    {'type': LayerType.Linear, 'params': {'in_features': 32 * 32, 'out_features': 128}},
    {'type': LayerType.ReLU, 'params': {}},
    {'type': LayerType.Dropout, 'params': {'p': 0.5}},
    {'type': LayerType.Linear, 'params': {'in_features': 128, 'out_features': 64}},
    {'type': LayerType.ReLU, 'params': {}},
    {'type': LayerType.Dropout, 'params': {'p': 0.5}},
    {'type': LayerType.Linear, 'params': {'in_features': 64, 'out_features': 7}},
]

# Weights and bias initialization
model_cfg.params = EasyDict()
model_cfg.params.init_type = WeightsInitType.normal
model_cfg.params.init_kwargs = {'mu': 0, 'sigma': 0.1}
model_cfg.params.zero_bias = True
