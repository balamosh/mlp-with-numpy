import os

from easydict import EasyDict

from utils.enums import SamplerType, TransformType

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))

data_cfg = EasyDict()

# Path to the directory with dataset files
data_cfg.path_to_data = os.path.join(ROOT_DIR, 'data', 'emotion_detection')
data_cfg.annot_filename = 'data_info.csv'

# Label mapping
data_cfg.label_mapping = {
    'angry': 0,
    'disgusted': 1,
    'fearful': 2,
    'happy': 3,
    'neutral': 4,
    'sad': 5,
    'surprised': 6
}
data_cfg.classes_num = 7

# Training configuration
data_cfg.sampler_type = SamplerType.Upsampling
data_cfg.train_transforms = [
    {'type': TransformType.Resize, 'params': {'size': (32, 32)}},
    {'type': TransformType.ToFloat, 'params': {}},
    {'type': TransformType.Normalize, 'params': {'a': -1, 'b': 1}},
]
data_cfg.eval_transforms = [
    {'type': TransformType.Resize, 'params': {'size': (32, 32)}},
    {'type': TransformType.ToFloat, 'params': {}},
    {'type': TransformType.Normalize, 'params': {'a': -1, 'b': 1}},
]
