import numpy as np
import pandas as pd

from configs.data_config import data_cfg
from configs.experiment_config import experiment_cfg
from configs.model_config import model_cfg
from dataloaders.dataloader import Dataloader
from datasets.emotions_dataset import EmotionsDataset
from executors.trainer import Trainer
from models.mlp import MLP
from modules.losses.cross_entropy_loss import CrossEntropyLoss
from transforms.image_transforms import Sequential
from transforms.target_transforms import OneHotEncoding
from utils.enums import SetType
from utils.metrics import balanced_accuracy_score
from utils.visualization import show_batch


def prepare_data():
    # Train dataset
    train_transforms = Sequential(data_cfg.train_transforms)
    train_dataset = EmotionsDataset(data_cfg, SetType.train, transforms=train_transforms)
    train_dataloader = Dataloader(train_dataset, batch_size=16, shuffle=True, sampler=data_cfg.sampler_type)

    batch = next(iter(train_dataloader))
    show_batch(batch, nrows=4, ncols=4)

    # Validation dataset
    validation_transforms = Sequential(data_cfg.eval_transforms)
    validation_dataset = EmotionsDataset(data_cfg, SetType.validation, validation_transforms)
    validation_dataloader = Dataloader(validation_dataset, batch_size=16, shuffle=False)

    batch = next(iter(validation_dataloader))
    show_batch(batch, nrows=4, ncols=4)


def forward_propagation():
    # Validation dataset
    validation_transforms = Sequential(data_cfg.eval_transforms)
    validation_dataset = EmotionsDataset(data_cfg, SetType.validation, validation_transforms)
    validation_dataloader = Dataloader(validation_dataset, batch_size=16, shuffle=False)

    # One-hot encoding
    one_hot_encoding = OneHotEncoding(classes_num=7)

    # MLP model
    model = MLP(model_cfg)
    model.train()

    # Loss function
    criterion = CrossEntropyLoss()

    # Get model outputs and targets
    model_outputs = []
    gradient = None
    for batch in validation_dataloader:
        # Get the model output and OHE targets for current batch
        logits = model(batch['image'])
        ohe_targets = batch['ohe_target']

        # Add the model output to list
        model_outputs.append(logits)

        # Get gradient from criterion
        gradient = criterion.backward(ohe_targets, logits)
        print(f'criterion gradient.shape: \n{gradient.shape}')
        print(f'criterion gradient: \n{gradient}')

        # Go through the model layers in the reverse order and use gradient as input at each layer
        for layer in reversed(model.layers):
            gradient = layer.backward(gradient)
        print(f'gradient.shape: \n{gradient.shape}')
        print(f'gradient: \n{gradient}')
    concat_model_outputs = np.concatenate(model_outputs)
    ohe_targets = one_hot_encoding(validation_dataset.labels)

    # Compute loss and balanced accuracy score
    loss = criterion(ohe_targets, concat_model_outputs)
    balanced_accuracy = balanced_accuracy_score(validation_dataset.labels, np.argmax(concat_model_outputs, axis=1))

    # Print calculated loss and balanced accuracy
    print(f'Loss: {loss:.5f}')
    print(f'Balanced accuracy: {balanced_accuracy:.5f}')
    print(f'Final gradient example: {gradient}')


def train():
    trainer = Trainer(experiment_cfg)

    # One batch overfitting
    # trainer.batch_overfit()

    # Model training
    trainer.fit()


def predict():
    trainer = Trainer(experiment_cfg, init_logger=False)

    # Get data to make predictions on
    eval_transforms = Sequential(data_cfg.eval_transforms)
    test_dataset = EmotionsDataset(data_cfg, SetType.test, transforms=eval_transforms)
    test_dataloader = Dataloader(test_dataset, experiment_cfg.train.batch_size, shuffle=False)

    # Get predictions
    model_path = experiment_cfg.best_checkpoint_name
    predictions, image_paths = trainer.predict(model_path, test_dataloader)

    # Save results to submission file
    test_results_df = pd.DataFrame({'ID': image_paths, 'prediction': predictions})
    test_results_df.to_csv('test_predictions.csv', index=False)


if __name__ == '__main__':
    # prepare_data()
    # forward_propagation()
    # train()
    predict()
