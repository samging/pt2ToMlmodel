"""ExportedProgram / TorchScript -> CoreML converter (main.py)."""

import sys

import coremltools as ct
import numpy as np
import pytest
import torch

import main
from conftest import TinyCnn, is_mlpackage, needs_macos
from main import DEFAULT_INPUT, DEFAULT_OUTPUT, calculate_tensor_shape, convert_exported, convert_with_flags


def test_calculate_tensor_shape():
    assert calculate_tensor_shape(torch.zeros(1, 3, 4)) == (1, 3, 4)


def test_calculate_tensor_shape_needs_a_shape():
    with pytest.raises(AttributeError, match="shape"):
        calculate_tensor_shape([1, 2, 3])


@needs_macos
def test_convert_exported_writes_an_mlpackage(tmp_path, program_path, capsys):
    out = tmp_path / "model.mlpackage"

    convert_exported(str(program_path), str(out))

    assert is_mlpackage(out)
    assert "model_from_pt2 coreML exported" in capsys.readouterr().out


@needs_macos
def test_converted_model_keeps_the_input_shape(tmp_path, program_path):
    out = tmp_path / "model.mlpackage"
    convert_exported(str(program_path), str(out))

    spec = ct.models.MLModel(str(out), skip_model_load=True).get_spec()

    (model_input,) = spec.description.input
    assert list(model_input.type.multiArrayType.shape) == [1, 3, 224, 224]
    assert len(spec.description.output) == 1


@needs_macos
def test_coreml_prediction_matches_pytorch(tmp_path, program_path, tiny_cnn):
    out = tmp_path / "model.mlpackage"
    convert_exported(str(program_path), str(out))
    model = ct.models.MLModel(str(out))
    x = torch.rand(1, 3, 224, 224)

    input_name = model.get_spec().description.input[0].name
    (prediction,) = model.predict({input_name: x.numpy()}).values()

    with torch.no_grad():
        np.testing.assert_allclose(prediction, tiny_cnn(x).numpy(), atol=1e-2, rtol=1e-2)


@needs_macos
def test_convert_with_flags_converts_a_traced_model(tmp_path, tiny_cnn, capsys):
    example = torch.rand(1, 3, 224, 224)
    out = tmp_path / "traced.mlpackage"

    convert_with_flags(torch.jit.trace(tiny_cnn, example), example, str(out))

    assert is_mlpackage(out)
    assert "model_from_trace coreML exported" in capsys.readouterr().out


@needs_macos
def test_build_mobilenet_saves_the_program_and_the_mlpackage(tmp_path, monkeypatch):
    monkeypatch.setattr(main.torchvision.models, "mobilenet_v2", TinyCnn)
    program = tmp_path / "built.pt2"
    out = tmp_path / "built.mlpackage"

    main.build_mobilenet(str(program), str(out))

    assert program.is_file()
    assert torch.export.load(str(program)).module()(torch.rand(1, 3, 224, 224)).shape == (1, 2)
    assert is_mlpackage(out)


def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    args = main.parse_args()
    assert args.input is None
    assert args.output == DEFAULT_OUTPUT


@needs_macos
def test_main_converts_the_given_program(tmp_path, monkeypatch, program_path):
    out = tmp_path / "cli.mlpackage"
    monkeypatch.setattr(sys, "argv", ["main.py", "--input", str(program_path), "--output", str(out)])

    main.main()

    assert is_mlpackage(out)


@needs_macos
def test_main_without_input_builds_the_default_model(tmp_path, monkeypatch):
    monkeypatch.setattr(main.torchvision.models, "mobilenet_v2", TinyCnn)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", "--output", "default.mlpackage"])

    main.main()

    assert (tmp_path / DEFAULT_INPUT).is_file()
    assert is_mlpackage(tmp_path / "default.mlpackage")
