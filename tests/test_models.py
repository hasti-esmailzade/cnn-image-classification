import ast
import pathlib
import unittest
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]

class ModelTests(unittest.TestCase):
    def test_architectures(self):
        for filename, shape in [('cats_dogs.py', (2, 3, 128, 128)), ('pneumonia_mnist.py', (2, 1, 28, 28))]:
            with self.subTest(filename=filename):
                tree = ast.parse((ROOT / filename).read_text())
                cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'CNN')
                ns = {'nn': nn, 'torch': torch}
                exec(compile(ast.Module(body=[cls], type_ignores=[]), filename, 'exec'), ns)
                model = ns['CNN']()
                result = model(torch.randn(*shape))
                self.assertEqual(tuple(result.shape), (2, 2))
                loss = nn.CrossEntropyLoss()(result, torch.tensor([0, 1]))
                loss.backward()
                self.assertTrue(torch.isfinite(loss).item())
