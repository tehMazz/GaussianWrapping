"""ParamGroup CLI: a bool that defaults to True must be switchable off (--no-opacity_reset for B6).

    python -m pytest -q gaussian_wrapping/tests/test_arguments.py      (CPU)
"""
import os
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import ModelParams, OptimizationParams, PipelineParams  # noqa: E402


def _parser():
    p = ArgumentParser()
    ModelParams(p), OptimizationParams(p), PipelineParams(p)
    return p


def test_defaults_unchanged():
    a = _parser().parse_args([])
    assert a.opacity_reset is True and a.prune_untouched is True
    assert a.prune_contrib is False and a.eval is False


def test_true_default_bools_can_be_turned_off():
    a = _parser().parse_args(["--no-opacity_reset", "--no-prune_untouched"])
    assert a.opacity_reset is False and a.prune_untouched is False


def test_false_default_bools_still_store_true():
    a = _parser().parse_args(["--prune_contrib", "--eval", "--opacity_reset"])
    assert a.prune_contrib is True and a.eval is True and a.opacity_reset is True
