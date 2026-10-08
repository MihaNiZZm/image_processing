"""Небольшая свёрточная сеть и циклы обучения для MNIST."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class TrainingMetrics:
    """Средняя функция потерь и accuracy за одну эпоху."""

    loss: float
    accuracy: float


@dataclass(frozen=True)
class ClassificationResult:
    """Результаты оценки классификатора в порядке исходного loader."""

    loss: float
    accuracy: float
    labels: np.ndarray
    predictions: np.ndarray
    images: np.ndarray


class MnistCNN(nn.Module):
    """Компактная CNN для серых изображений MNIST размером 28×28."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def _finish_metrics(loss_sum: float, correct: int, total: int) -> TrainingMetrics:
    if total == 0:
        raise ValueError("DataLoader не содержит примеров")
    return TrainingMetrics(loss=loss_sum / total, accuracy=correct / total)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str | torch.device = "cpu",
) -> TrainingMetrics:
    """Обучить модель одну эпоху и вернуть средние метрики."""
    target_device = torch.device(device)
    model.to(target_device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(target_device)
        labels = labels.to(target_device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = labels.shape[0]
        loss_sum += float(loss.detach()) * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += batch_size
    return _finish_metrics(loss_sum, correct, total)


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device = "cpu",
) -> ClassificationResult:
    """Оценить модель и собрать данные для confusion matrix и галереи ошибок."""
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    total = 0
    label_batches: list[np.ndarray] = []
    prediction_batches: list[np.ndarray] = []
    image_batches: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in loader:
            device_images = images.to(target_device)
            device_labels = labels.to(target_device)
            logits = model(device_images)
            loss = criterion(logits, device_labels)
            predictions = logits.argmax(dim=1)
            batch_size = labels.shape[0]
            loss_sum += float(loss) * batch_size
            correct += int((predictions == device_labels).sum().item())
            total += batch_size
            label_batches.append(labels.detach().cpu().numpy())
            prediction_batches.append(predictions.detach().cpu().numpy())
            image_batches.append(images[:, 0].detach().cpu().numpy())
    metrics = _finish_metrics(loss_sum, correct, total)
    return ClassificationResult(
        loss=metrics.loss,
        accuracy=metrics.accuracy,
        labels=np.concatenate(label_batches),
        predictions=np.concatenate(prediction_batches),
        images=np.concatenate(image_batches),
    )


def misclassified_indices(
    labels: np.ndarray,
    predictions: np.ndarray,
    limit: int = 16,
) -> np.ndarray:
    """Вернуть первые индексы ошибочных предсказаний."""
    if not isinstance(labels, np.ndarray) or not isinstance(predictions, np.ndarray):
        raise ValueError("labels и predictions должны быть массивами NumPy")
    if labels.ndim != 1 or predictions.ndim != 1 or labels.shape != predictions.shape:
        raise ValueError("labels и predictions должны иметь одинаковую одномерную форму")
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit должен быть положительным целым числом")
    return np.flatnonzero(labels != predictions)[:limit]
