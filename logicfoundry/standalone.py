"""Standalone zero-DB CPU inference server for any exported .lkm model file.

Launch via:
    python -m logicfoundry.manage serve path/to/model.lkm --port 8095

This is the platform's entry point to the ``lkm`` library (see
docs/LKM_LIBRARY.md). It trusts the platform signing key and pairs the model
with the platform's env-configured Thinking Engine (THINKING_URL / THINKING_MODEL).
Outside the platform, install the library and use ``lkm serve`` instead.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from lkm import LKM, LLM
from lkm.server import create_app

from .artifact import public
from .thinking import ENGINE as THINKING_ENGINE


def create_standalone_app(
    lkm_path: str | Path,
    *,
    model_name: str | None = None,
    verify_signature: bool = True,
) -> FastAPI:
    model = LKM.load(
        lkm_path,
        name=model_name,
        public_key=public() if verify_signature else None,
        verify=verify_signature,
    )
    return create_app(
        model,
        llm=LLM.from_engine(THINKING_ENGINE),
        strict_model_names=False,
        strict_system=True,
        # `manage serve` has always accepted derived facts on /lkm/v1/evaluate.
        allow_derived_inputs=True,
        title=f"LogicFoundry Standalone LKM ({model.name})",
    )
