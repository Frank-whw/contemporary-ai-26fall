"""Offline assertions for splits, preprocessing, and the three model paths."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import image_transform, split_indices
from src.models import NATIVE_32, build_model, set_training_mode
from src.robustness import Corruption
from src.train import ALL_CONFIGS, CONFIGS, SUPPLEMENT, make_optimizer


class Lab3Test(unittest.TestCase):
    def test_stratified_split_is_persisted_and_disjoint(self):
        labels = np.repeat(np.arange(10), 5000)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "split.npz"
            train, val = split_indices(labels, path)
            loaded_train, loaded_val = split_indices(labels, path)
        self.assertEqual(len(train), 45000)
        self.assertEqual(len(val), 5000)
        self.assertEqual(len(np.intersect1d(train, val)), 0)
        np.testing.assert_array_equal(np.bincount(labels[val]), np.full(10, 500))
        np.testing.assert_array_equal(train, loaded_train)
        np.testing.assert_array_equal(val, loaded_val)

    def test_preprocessing_and_model_output_shapes(self):
        image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        for name in ALL_CONFIGS:
            with self.subTest(name=name):
                size = 32 if name == "scratch" or name in NATIVE_32 else 224
                sample = image_transform(name, training=False)(image)
                self.assertEqual(sample.shape, (3, size, size))
                self.assertEqual(image_transform(name, training=True)(image).shape, sample.shape)
                model = build_model(name, pretrained=False).eval()
                with torch.inference_mode():
                    self.assertEqual(model(sample.unsqueeze(0)).shape, (1, 10))
                if name == "scratch":
                    self.assertTrue(torch.all(sample == -1))
                    self.assertEqual(sum(p.numel() for p in model.parameters()), 1148874)

    def test_head_only_updates_classifier_and_freezes_batch_norm(self):
        name = "resnet_head"
        config = CONFIGS[name]
        model = build_model(name, pretrained=False)
        set_training_mode(model, name)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        self.assertFalse(any(module.training for module in model.modules()
                             if isinstance(module, nn.BatchNorm2d)))
        optimizer = make_optimizer(model, config, config.lr)
        model(torch.randn(2, 3, 224, 224)).sum().backward()
        optimizer.step()
        for key, value in model.state_dict().items():
            if key.startswith("fc."):
                self.assertFalse(torch.equal(before[key], value), key)
            else:
                self.assertTrue(torch.equal(before[key], value), key)

    def test_full_optimizer_uses_differential_rates_and_two_dimensional_decay(self):
        name = "resnet_full"
        config = CONFIGS[name]
        model = build_model(name, pretrained=False)
        optimizer = make_optimizer(model, config, config.lr)
        names = {id(parameter): name for name, parameter in model.named_parameters()}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                rate = config.lr if names[id(parameter)].startswith("fc.") else config.backbone_lr
                self.assertEqual(group["lr"], rate)
                self.assertEqual(group["weight_decay"],
                                 config.weight_decay if parameter.ndim == 2 else 0)

    def test_native_resnet_keeps_resolution_and_decays_convolutions(self):
        for name in SUPPLEMENT:
            with self.subTest(name=name):
                model = build_model(name, pretrained=False)
                self.assertEqual(model.conv1.stride, (1, 1))
                self.assertIsInstance(model.maxpool, nn.Identity)
                features = model.layer1(model.relu(model.bn1(model.conv1(
                    torch.randn(1, 3, 32, 32)))))
                self.assertEqual(features.shape[-2:], (32, 32))
                optimizer = make_optimizer(model, SUPPLEMENT[name], SUPPLEMENT[name].lr)
                for group in optimizer.param_groups:
                    for parameter in group["params"]:
                        self.assertEqual(group["weight_decay"],
                                         5e-4 if parameter.ndim in (2, 4) else 0)

    def test_corruptions_darken_and_blank_the_center(self):
        image = Image.fromarray(np.full((32, 32, 3), 200, dtype=np.uint8))
        dark = np.asarray(Corruption(brightness=0.5)(image))
        self.assertTrue(np.all(dark == 100))
        occluded = np.asarray(Corruption(occlusion=12)(image))
        self.assertTrue(np.all(occluded[10:22, 10:22] == 0))
        self.assertEqual(int((occluded == 0).all(axis=2).sum()), 144)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
