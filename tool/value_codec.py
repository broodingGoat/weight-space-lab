"""Type-preserving JSON representation for small functional test results."""
import json
import math


def encode(value, depth=0):
    if depth > 50:
        raise ValueError('Result nesting too deep')
    kind = type(value).__name__
    if value is None or type(value) in (bool, int, str):
        return [kind, value]
    if type(value) is float:
        if not math.isfinite(value): raise ValueError('Nonfinite result')
        return [kind, value]
    if type(value) in (list, tuple):
        if len(value) > 10_000: raise ValueError('Result too large')
        return [kind, [encode(x, depth+1) for x in value]]
    if type(value) is dict:
        if len(value) > 10_000: raise ValueError('Result too large')
        pairs = [[encode(k, depth+1), encode(v, depth+1)] for k,v in value.items()]
        return ['dict', sorted(pairs, key=lambda p: json.dumps(p[0], sort_keys=True))]
    raise ValueError('Unsupported return type: '+kind)
