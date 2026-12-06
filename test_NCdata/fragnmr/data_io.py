"""Peak annotations and vocabulary used by the spectrum encoder."""
import ast
import json
import math
import re

import numpy as np

MULTS = ['<missing>', '<other>', 's', 'd', 't', 'q', 'm', 'br', 'dd', 'dt', 'td',
         'ddd', 'ddt', 'dq', 'qd', 'tt', 'quint', 'sept', 'dddd', 'ddq', 'ddp', 'dqd', 'bs', 'bd']


SOLVENTS = ['<missing>', '<other>', 'cdcl3', 'dmso', 'cd3od', 'd2o', 'acetone',
            'c6d6', 'cd3cn', 'cd2cl2', 'thf', 'dmf', 'c5d5n']


def pick(row, keys):
    return next((row[k] for k in keys if k in row and row[k] is not None), None)


def number(x):
    if x is None:
        return None
    if isinstance(x, str):
        match = re.search(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', x)
        if not match:
            return None
        x = match[0]
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def unpack(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, str):
        if not x.strip() or x.lower() in ('none', 'nan', 'null'):
            return None
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return ast.literal_eval(x)
    return x


def mult_id(x):
    s = re.sub(r'[ ._-]', '', str(x or '').lower())
    s = {'brs': 'bs', 'brd': 'bd', 'broad': 'br', 'p': 'quint', 'hept': 'sept',
         'quintet': 'quint', 'septet': 'sept'}.get(s, s)
    return 0 if not s else MULTS.index(s) if s in MULTS else 1


def solvent_id(x):
    s = re.sub(r'[\s_{}-]', '', str(x or '').lower())
    aliases = {'dmso': 'dmso', 'acetone': 'acetone', 'thf': 'thf', 'dmf': 'dmf'}
    for prefix, name in aliases.items():
        if s.startswith(prefix):
            s = name
    return 0 if not s else SOLVENTS.index(s) if s in SOLVENTS else 1


def parse_peaks(raw, nucleus):
    """H：(multiplicity, J列表, '3H', delta1, delta2)。C：(delta,multiplicity,J)。"""
    items = unpack(raw)
    if items is None:
        return []
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, (list, tuple)):
        items = [items]
    result = []
    for p in items:
        p = unpack(p) if isinstance(p, np.ndarray) else p
        integral = mult = js = lo = hi = None
        if isinstance(p, dict):
            ppm = number(pick(p, ('ppm', 'centroid', 'delta', 'delta (ppm)', 'shift')))
            lo = number(pick(p, ('lo', 'rangeMin', 'range_min', 'delta_min')))
            hi = number(pick(p, ('hi', 'rangeMax', 'range_max', 'delta_max')))
            integral = number(pick(p, ('integral', 'nH', 'nh', 'integration')))
            mult = pick(p, ('mult', 'category', 'multiplicity', 'multiplicity_raw'))
            js = pick(p, ('j', 'j_values', 'jvalue', 'jValue', 'J', 'J (Hz)', 'coupling', 'couplings'))
        elif isinstance(p, (list, tuple)):
            if nucleus == 'H' and len(p) == 5 and isinstance(p[0], str):
                mult, js, integral, lo, hi = p
                lo, hi, integral = number(lo), number(hi), number(integral)
                ppm = None
            elif nucleus == 'C':
                ppm = number(p[0]); mult = p[1] if len(p) > 1 else None
                js = p[2] if len(p) > 2 else None
            else:
                raise ValueError('unknown_H_peak_format')
        else:
            ppm = number(p)
        if lo is not None and hi is not None:
            lo, hi = sorted((lo, hi))
            ppm = (lo + hi) / 2 if ppm is None else ppm
        if ppm is None:
            raise ValueError('invalid_peak_' + nucleus)
        bounds = (-3, 17) if nucleus == 'H' else (-50, 300)
        if not bounds[0] <= ppm <= bounds[1] or any(v is not None and not bounds[0] <= v <= bounds[1] for v in (lo, hi)):
            raise ValueError('shift_outlier_' + nucleus)
        if integral is not None and integral <= 0:
            raise ValueError('invalid_integral')
        if isinstance(js, str):
            s = js.strip()
            if s.startswith('['):
                js = unpack(s)
            elif s.lower() in ('', 'none', 'nan', 'null'):
                js = None
            else:
                # NMRPeak LMDB 用 '8.1_2.3_'；单峰/多重峰无J常写作 '_'。
                js = [x for x in re.split('[,;_]', s.replace('J=', '').replace('J =', '')) if x.strip()]
        if js is not None:
            js = list(js) if isinstance(js, (list, tuple, np.ndarray)) else [js]
            parsed = [number(x) for x in js]
            if any(x is None for x in parsed):
                raise ValueError('invalid_J')
            js = sorted(parsed)
        result.append({'ppm': ppm, 'lo': lo, 'hi': hi, 'integral': integral,
                       'mult': None if mult is None else str(mult), 'j': js})
    return sorted(result, key=lambda p: p['ppm'])
