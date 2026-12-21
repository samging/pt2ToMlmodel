"""pytest setup: main.py imports as it does from the command line; small models keep the CoreML conversions fast."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

CONVERTER_DIR = Path(__file__).resolve().parent.parent
if str(CONVERTER_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERTER_DIR))

needs_macos = pytest.mark.skipif(sys.platform != "darwin", reason="saving an .mlpackage needs macOS")


class TinyCnn(nn.Module):
    """Stands in for MobileNetV2: same input (1, 3, 224, 224), no weights to download."""

    def __init__(self, *_, **__):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, stride=4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(self.pool(torch.relu(self.conv(x))).flatten(1))


@pytest.fixture
def tiny_cnn() -> nn.Module:
    torch.manual_seed(0)
    return TinyCnn().eval()


@pytest.fixture
def program_path(tmp_path, tiny_cnn) -> Path:
    path = tmp_path / "tiny.pt2"
    torch.export.save(torch.export.export(tiny_cnn, (torch.rand(1, 3, 224, 224),)), str(path))
    return path


def is_mlpackage(path: Path) -> bool:
    return path.is_dir() and (path / "Manifest.json").is_file()
