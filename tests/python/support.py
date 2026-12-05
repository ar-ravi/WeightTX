import importlib
import json
import struct
import unittest
from functools import cache


@cache
def _import_optional(name):
    try:
        return importlib.import_module(name), None
    except (ImportError, RuntimeError) as error:
        return None, str(error)


def optional(name):
    module, error = _import_optional(name)
    if module is None:
        raise unittest.SkipTest(f"{name} unavailable: {error}")
    return module


def make_checkpoint(path, entries):
    header = {}
    body = bytearray()
    for name, (dtype, array) in entries.items():
        payload = array.tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape),
                        "data_offsets": [len(body), len(body) + len(payload)]}
        body.extend(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + body)
