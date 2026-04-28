from typing import Union

import numpy as np


class BaseSampler:
    """A base class for sampling dataset indices."""

    def __init__(self, dataset, shuffle: bool):
        self.indices = np.arange(len(dataset))
        self.labels = dataset.labels
        self.shuffle = shuffle

    def _get_indices(self) -> Union[np.ndarray, list]:
        raise NotImplementedError

    def __iter__(self):
        """Iterates over indices."""
        indices = self._get_indices()
        if self.shuffle:
            indices = np.random.permutation(indices)
        return iter(indices)


class DefaultSampler(BaseSampler):
    """A default sampler iterating over samples without any changes."""

    def _get_indices(self):
        return self.indices


class UpsamplingSampler(BaseSampler):
    """A sampler upsampling minority class.

    Upsampling is a technique used to create additional data points of the minority class to balance class labels.
        This is usually done by duplicating existing samples or creating new ones.
    """

    def __init__(self, dataset, shuffle: bool):
        super().__init__(dataset, shuffle)

        unique_labels, unique_label_counts = np.unique_counts(self.labels)

        # Get max number of elements per class
        self.max_count = np.max(unique_label_counts)

        # Create a dict with unique labels as keys and corresponding indices as values
        self.class_indices = {
            label: np.where(label == self.labels)[0].tolist()
            for label in unique_labels
        }

    def _get_indices(self):
        indices = []

        for _, curr_indices in self.class_indices.items():
            indices.extend(curr_indices)
            upsample_amount = self.max_count - len(curr_indices)
            if upsample_amount > 0:
                indices.extend(np.random.choice(curr_indices, size=upsample_amount, replace=True).tolist())

        return indices
