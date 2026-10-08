import unittest

import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError:
    torch = None
    DataLoader = None
    TensorDataset = None

try:
    from cv_labs.mnist_cnn import (
        MnistCNN,
        evaluate_classifier,
        misclassified_indices,
        train_one_epoch,
    )
except ModuleNotFoundError:
    MnistCNN = None
    evaluate_classifier = None
    misclassified_indices = None
    train_one_epoch = None


@unittest.skipIf(torch is None, "PyTorch ещё не установлен")
class MnistCnnTest(unittest.TestCase):
    def setUp(self):
        functions = (MnistCNN, evaluate_classifier, misclassified_indices, train_one_epoch)
        self.assertTrue(all(item is not None for item in functions), "cv_labs.mnist_cnn API отсутствует")
        generator = torch.Generator().manual_seed(7)
        images = torch.rand((12, 1, 28, 28), generator=generator)
        labels = torch.arange(12) % 10
        self.loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)

    def test_network_maps_mnist_batch_to_ten_logits(self):
        """Catches a wrong input layout or classifier output size."""
        model = MnistCNN()

        logits = model(torch.zeros((4, 1, 28, 28)))

        self.assertEqual(tuple(logits.shape), (4, 10))
        self.assertTrue(torch.isfinite(logits).all())

    def test_training_epoch_updates_parameters_and_reports_metrics(self):
        """Catches a training loop that never backpropagates or steps the optimizer."""
        torch.manual_seed(3)
        model = MnistCNN()
        before = [parameter.detach().clone() for parameter in model.parameters()]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

        metrics = train_one_epoch(model, self.loader, optimizer, device="cpu")

        self.assertGreater(metrics.loss, 0)
        self.assertGreaterEqual(metrics.accuracy, 0)
        self.assertLessEqual(metrics.accuracy, 1)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))

    def test_evaluation_returns_predictions_labels_images_and_accuracy(self):
        """Catches shuffled outputs or accuracy computed on the wrong denominator."""
        model = MnistCNN()

        result = evaluate_classifier(model, self.loader, device="cpu")

        self.assertEqual(result.labels.shape, (12,))
        self.assertEqual(result.predictions.shape, (12,))
        self.assertEqual(result.images.shape, (12, 28, 28))
        self.assertGreaterEqual(result.accuracy, 0)
        self.assertLessEqual(result.accuracy, 1)
        self.assertAlmostEqual(
            result.accuracy,
            float(np.mean(result.labels == result.predictions)),
        )

    def test_misclassified_indices_keep_order_and_respect_limit(self):
        """Catches selecting correct predictions or ignoring the requested gallery size."""
        labels = np.array([0, 1, 2, 3, 4, 5])
        predictions = np.array([0, 7, 2, 8, 9, 5])

        indices = misclassified_indices(labels, predictions, limit=2)

        np.testing.assert_array_equal(indices, np.array([1, 3]))

    def test_empty_loader_and_invalid_gallery_inputs_are_rejected(self):
        """Catches division by zero and mismatched label/prediction arrays."""
        model = MnistCNN()
        empty = DataLoader(
            TensorDataset(torch.empty((0, 1, 28, 28)), torch.empty((0,), dtype=torch.long)),
            batch_size=4,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        with self.assertRaises(ValueError):
            train_one_epoch(model, empty, optimizer)
        with self.assertRaises(ValueError):
            evaluate_classifier(model, empty)
        with self.assertRaises(ValueError):
            misclassified_indices(np.array([1, 2]), np.array([1]), limit=3)
        with self.assertRaises(ValueError):
            misclassified_indices(np.array([1]), np.array([0]), limit=0)


if __name__ == "__main__":
    unittest.main()
