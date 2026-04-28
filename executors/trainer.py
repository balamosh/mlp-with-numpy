import os

import numpy as np
from tqdm.auto import tqdm

from dataloaders.dataloader import Dataloader
from datasets.emotions_dataset import EmotionsDataset
from models.mlp import MLP
from modules.losses.cross_entropy_loss import CrossEntropyLoss
from modules.optimizers.sgd import SGD
from transforms.image_transforms import Sequential
from utils.common_functions import read_file, set_seed, write_file
from utils.enums import SetType
from utils.logger import NeptuneLogger
from utils.metrics import balanced_accuracy_score, confusion_matrix
from utils.visualization import plot_confusion_matrix


class Trainer:
    """A class for model training."""

    def __init__(self, config, init_logger: bool = True):
        self.config = config
        set_seed(self.config.seed)

        self._prepare_data()
        self._prepare_model()

        self._init_logger(init_logger)

    def _init_logger(self, init_logger: bool):
        if init_logger:
            self.logger = NeptuneLogger(self.config.neptune)
            if not self.config.train.continue_train:
                self.logger.log_hyperparameters(self.config)

    def _prepare_data(self):
        """Prepares training and validation data."""
        data_cfg = self.config.data
        batch_size = self.config.train.batch_size

        train_transforms = Sequential(data_cfg.train_transforms)
        validation_transforms = Sequential(data_cfg.eval_transforms)

        self.train_dataset = EmotionsDataset(data_cfg, SetType.train, transforms=train_transforms)
        self.train_dataloader = Dataloader(self.train_dataset, batch_size, shuffle=True, sampler=data_cfg.sampler_type)
        self.eval_train_dataloader = Dataloader(self.train_dataset, batch_size, shuffle=False)

        self.validation_dataset = EmotionsDataset(data_cfg, SetType.validation, transforms=validation_transforms)
        self.validation_dataloader = Dataloader(self.validation_dataset, batch_size=batch_size, shuffle=False)

    def _prepare_model(self):
        """Prepares model, optimizer and loss function."""
        self.model = MLP(self.config.model)
        self.optimizer = SGD(self.model, learning_rate=self.config.train.learning_rate)
        self.criterion = CrossEntropyLoss()

    def save(self, filepath: str):
        """Saves trained model."""
        checkpoint = {'model': self.model.get_params()}
        os.makedirs(self.config.checkpoints_dir, exist_ok=True)
        write_file(checkpoint, os.path.join(self.config.checkpoints_dir, filepath))

    def load(self, filepath: str):
        """Loads trained model."""
        checkpoint = read_file(os.path.join(self.config.checkpoints_dir, filepath))
        self.model.load_params(checkpoint['model'])

    def update_best_params(self, valid_metric: float, best_metric: float) -> float:
        """Updates best parameters: saves model if metrics exceeds the best values achieved."""
        if best_metric < valid_metric:
            self.save(self.config.best_checkpoint_name)
            best_metric = valid_metric
        return best_metric

    def make_step(self, batch: dict, update_model: bool = False) -> (float, np.ndarray):
        """This method performs one step, including forward pass, calculation of the target function, backward
        pass and updating the model weights (if update_model is True).

        Args:
            batch: A batch data dictionary.
            update_model: If True it is necessary to perform a backward pass and update the model weights.

        Returns:
            loss: The loss function value.
            output: The model output (batch_size x classes_num).
        """
        # Get the model output and OHE targets for batch
        output = self.model(batch['image'])
        targets = batch['ohe_target']

        # Compute loss
        loss = self.criterion(targets, output)

        # Make backward propagation if necessary
        if update_model:
            self.optimizer.zero_grad()
            grad = self.criterion.backward(targets, output)
            self.optimizer.backward(grad)
            self.optimizer.step()

        return loss, output

    def train_epoch(self):
        """Trains the model on training data for one epoch.

        The method goes through all train_dataloader batches and calls the self.make_step() method at each step.
        """
        self.model.train()
        pbar = tqdm(self.train_dataloader, leave=False)
        for batch in pbar:
            loss, output = self.make_step(batch, update_model=True)
            predictions = output.argmax(axis=-1)
            balanced_accuracy = balanced_accuracy_score(batch['target'], predictions)
            if hasattr(self, 'logger'):
                self.logger.save_metrics(SetType.train, 'loss', loss)
                self.logger.save_metrics(SetType.train, 'balanced_accuracy', balanced_accuracy)
            pbar.set_description(f'Loss: {loss:.5f} Balanced accuracy: {balanced_accuracy:.5f}')

    def fit(self):
        """The main model training loop."""
        best_metric = 0
        start_epoch = 0

        if self.config.train.continue_train:
            start_epoch = self.config.train.checkpoint_from_epoch
            self.load(self.config.checkpoint_name % start_epoch)
            start_epoch += 1

        pbar = tqdm(range(start_epoch, self.config.num_epochs))
        for epoch in pbar:
            self.train_epoch()
            self.evaluate(epoch, self.eval_train_dataloader, SetType.train)
            valid_metric = self.evaluate(epoch, self.validation_dataloader, SetType.validation)
            if not epoch % self.config.checkpoint_save_frequency:
                self.save(self.config.checkpoint_name % epoch)
            best_metric = self.update_best_params(valid_metric, best_metric)
            pbar.set_description(f'Best metric: {best_metric:.5f}')

    def evaluate(self, epoch: int, dataloader: Dataloader, set_type: SetType) -> float:
        """Evaluation.

        The method is used to make the model performance evaluation on training/validation/test data.

        Args:
            epoch: A current training epoch.
            dataloader: The dataloader for the chosen set type.
            set_type: The set type chosen to evaluate.
        """
        self.model.eval()

        all_loss = []
        all_outputs, all_labels = [], []

        for batch in dataloader:
            loss, output = self.make_step(batch, update_model=False)
            all_loss.append(loss)
            all_outputs.append(output)
            all_labels.append(batch['target'])

        total_loss = np.mean(all_loss)
        metric = balanced_accuracy_score(np.concatenate(all_labels), np.concatenate(all_outputs).argmax(axis=-1))
        if hasattr(self, 'logger'):
            self.logger.save_metrics(set_type, 'loss', total_loss)
            self.logger.save_metrics(set_type, 'balanced_accuracy', metric)

        return metric
        # TODO:
        #    Get total loss (by averaging gathered losses) and metrics values (using gathered outputs to get
        #           predictions with argmax), log them with logger. You can also make CM using plot_confusion_matrix()
        #           method and log it using self.logger.save_plot. Return calculated metric value

    def predict(self, model_path: str, dataloader: Dataloader) -> (np.ndarray, np.ndarray):
        """Gets the model predictions for a given dataloader."""
        self.load(model_path)
        self.model.eval()
        all_outputs, all_image_paths = [], []

        for batch in dataloader:
            all_image_paths.append(batch['path'])
            all_outputs.append(self.model(batch['image']))

        predictions = np.concatenate(all_outputs).argmax(axis=-1)
        image_paths = np.concatenate(all_image_paths)

        return predictions, image_paths

    def batch_overfit(self):
        """One batch overfitting.

        This feature can be useful for debugging and evaluating your model's ability to learn and update its weights.
        """
        self.model.train()
        batch = next(iter(self.train_dataloader))
        pbar = tqdm(range(self.config.overfit.num_iterations))
        for _ in pbar:
            loss, output = self.make_step(batch, update_model=True)
            predictions = np.argmax(output, axis=1)
            balanced_accuracy = balanced_accuracy_score(batch['target'], predictions)
            if hasattr(self, 'logger'):
                self.logger.save_metrics(SetType.train, 'loss', loss)
                self.logger.save_metrics(SetType.train, 'balanced_accuracy', balanced_accuracy)
            pbar.set_description(f'Loss: {loss:.5f} Balanced accuracy: {balanced_accuracy:.5f}')
