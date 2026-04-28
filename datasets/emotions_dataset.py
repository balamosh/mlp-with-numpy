import os

import cv2

from transforms.target_transforms import OneHotEncoding
from utils.common_functions import read_dataframe_file
from utils.enums import SetType


class EmotionsDataset:
    """A class for the Emotions dataset. This class defines how data is loaded."""

    def __init__(self, config, set_type: SetType, transforms=None):
        self.config = config
        self.set_type = set_type
        self.transforms = transforms

        # Read the annotation file that contains the image path, set_type, and target values for the entire dataset
        annotation = read_dataframe_file(os.path.join(config.path_to_data, config.annot_filename))

        # Filter the annotation file according to the set_type
        self.annotation = annotation[annotation['set'] == self.set_type.name]

        # Get image paths from annotation dataframe's 'path' column
        self._paths = self.annotation['path'].to_numpy()

        if set_type != SetType.test:
            # Make mapping from annotation dataframe's 'target' column to int values
            self._targets = self.annotation['target'].map(self.config.label_mapping).to_numpy()

            # Create OHE representation of targets
            self._ohe_targets = OneHotEncoding(self.config.classes_num)(self._targets)
        else:
            self._targets = None
            self._ohe_targets = None

    @property
    def labels(self):
        return self._targets

    def __len__(self):
        """Returns the number of samples in the dataset"""
        return self.annotation.shape[0]

    def __getitem__(self, idx: int) -> dict:
        """Loads and returns one sample from a dataset with the given idx index.

        Returns:
            A dict with the following data:
                {
                    'image': image (numpy.ndarray),
                    'target': target (int),
                    'ohe_target': ohe target (numpy.ndarray),
                    'path': image path (str)
                }
        """
        # Check if idx is within bounds
        if idx < 0:
            idx += len(self)
        if not (0 <= idx < len(self)):
            raise IndexError(f"Index {idx} out of range")

        # Get image path
        image_path = os.path.normpath(self._paths[idx])
        image_path = os.path.join(self.config.path_to_data, image_path)
        image_path = str(image_path) # is this line necessary?

        # Read the image
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        # Call transforms functions (if set up)
        if self.transforms is not None:
            image = self.transforms(image)

        # Extract the corresponding label
        if self.set_type != SetType.test:
            target = int(self._targets[idx])
            ohe_target = self._ohe_targets[idx]
        else:
            target = None
            ohe_target = None

        return {
                    'image': image,
                    'target': target,
                    'ohe_target': ohe_target,
                    'path': image_path
                }
