"""lkm: run LogicFoundry Logical Knowledge Models (.lkm) anywhere.

    import lkm

    model = lkm.load("loans.lkm", public_key="...")           # verify + load
    model.evaluate("loan_eligible", {"days": 10, "staff": True})
    model.ask("How long can staff borrow a laptop?").text        # deterministic

    llm = lkm.LLM.ollama("qwen3:1.7b")                           # pair a small LLM
    model.ask("Can I keep a laptop two weeks?", llm=llm).text

    app = lkm.create_app(model, llm=llm)                         # OpenAI-compatible API

See docs/LKM_LIBRARY.md for the complete guide.
"""

from .llm import DEFAULT_MODEL, LLM, LlamaCppServer, default_home
from .model import LKM, Answer, AuthorityError, LKMError, SignatureRequired, load

__version__ = "1.0.0"


def create_app(*args, **kwargs):
    """Build the OpenAI-compatible FastAPI app (needs the ``serve`` extra)."""
    from .server import create_app as _create_app

    return _create_app(*args, **kwargs)


def serve(*args, **kwargs):
    """Run the OpenAI-compatible server with uvicorn (needs the ``serve`` extra)."""
    from .server import serve as _serve

    return _serve(*args, **kwargs)


__all__ = [
    "LKM",
    "Answer",
    "LLM",
    "LlamaCppServer",
    "LKMError",
    "AuthorityError",
    "SignatureRequired",
    "DEFAULT_MODEL",
    "load",
    "create_app",
    "serve",
    "default_home",
    "__version__",
]
