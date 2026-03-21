import numpy as np


def _apply_numpy_compat_aliases():
    alias_map = {
        "float": float,
        "int": int,
        "bool": bool,
        "complex": complex,
        "object": object,
        "long": int,
    }
    for alias_name, target in alias_map.items():
        if alias_name not in np.__dict__:
            setattr(np, alias_name, target)


_apply_numpy_compat_aliases()
