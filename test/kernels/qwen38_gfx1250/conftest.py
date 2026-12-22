# SPDX-License-Identifier: Apache-2.0
"""pytest set-up of the Qwen3.8-Flash-Next gfx1250 stage tests.

The directory is the package ``qwen38_gfx1250`` (``from qwen38_gfx1250 import
fixtures, reference, mailbox_host``; pytest puts ``test/kernels`` on the path).
Fixtures are dumps under ``$QWEN38_FIXTURE_DIR/fx`` (``run.sh`` mounts the shared
``qwen_workspace/mono_fixtures`` there); a missing one skips its tests with the
command that builds it.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# the stage packages' helper modules beside the tests import flat (``s6/...``)
if HERE not in sys.path:
    sys.path.append(HERE)


def on_gfx1250() -> bool:
    return bool(
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    )


needs_gpu = pytest.mark.skipif(not on_gfx1250(), reason="needs a gfx1250 GPU")


def pytest_configure(config):
    # a test process computes as SGLang's scheduler process does (reference.setup)
    if on_gfx1250():
        from qwen38_gfx1250 import reference

        reference.setup()


def load_fixture(name: str, device: str = "cuda", kv_fp8: bool = False):
    """``fixtures.load(name)``, or skip with the command that builds it."""
    from qwen38_gfx1250 import fixtures

    try:
        return fixtures.load(name, device=device, kv_fp8=kv_fp8)
    except FileNotFoundError as e:
        pytest.skip(str(e))


_LOADED: dict = {}


@pytest.fixture(scope="session")
def fixture_of():
    """``fixture_of("r1")``: a dumped fixture, loaded once a session."""

    def get(name: str, kv_fp8: bool = False):
        if (name, kv_fp8) not in _LOADED:
            _LOADED[name, kv_fp8] = load_fixture(name, kv_fp8=kv_fp8)
        return _LOADED[name, kv_fp8]

    return get
