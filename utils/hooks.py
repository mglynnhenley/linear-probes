"""PyTorch forward hook utilities."""

from typing import Callable


def add_hooks(module, hook_fn: Callable) -> list:
    """Register a forward hook on a module and return the hook handle."""
    handle = module.register_forward_hook(hook_fn)
    return [handle]
