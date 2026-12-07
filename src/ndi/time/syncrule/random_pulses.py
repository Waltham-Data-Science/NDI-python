"""
ndi.time.syncrule.randomPulses - Sync rule for random pulse sequences.

This module provides the ndi_time_syncrule_randomPulses sync rule that
synchronizes two DAQ systems that recorded a shared random (irregular) pulse
sequence. Runs of consecutive inter-pulse intervals act as fingerprints: a
run seen by both DAQ systems identifies the same pulses on both clocks, and a
straight-line fit to the matched pulse times gives the mapping (shift and
scale, so clock drift is corrected).

CHANNEL STRINGS: daqsystem_ch1 and daqsystem_ch2 name the channel that
carries the pulses on each DAQ system, as a channel type followed by a
channel number, with an optional threshold suffix for analog event types::

    'dep1'       - rising edges of digital input 1
    'mk1'        - marker channel 1
    'aep2_t1.5'  - upward crossings of 1.5 (volts) on analog input 2
    'aen3_t-0.5' - downward crossings of -0.5 on analog input 3
    'aep_t1.5'   - upward crossings of 1.5 on the FIRST LOGICAL CHANNEL of
                   the DAQ system (no channel number; see below)

FIRST LOGICAL CHANNEL: if the channel number is omitted, the channel is
looked up separately for each epoch in that epoch's probe map
(epochprobemap): the rule takes the first entry whose devicestring names this
DAQ system and uses the first channel of its devicestring. For example, with
the epochprobemap line::

    sync   1   sync   vhspike2_sync:ai2   subject@lab.org

'aep_t1.5' reads analog input 2 for that epoch. An epoch whose probe map has
no such entry yields no mapping (or an error if errorOnFailure is true).

READING IN CHUNKS: long recordings are not read whole. Each epoch is read in
chunks of chunkDuration seconds (default 600), and only as much as the match
needs:

1. The shorter of the two epochs is the "probe". Its first chunk that has
   pulses is read (more chunks are added if it has fewer than 50 pulses).
2. The other epoch is scanned chunk by chunk (two adjacent chunks at a time)
   for pulses that match the probe. A candidate match must line up at least
   20 pulses and 90% of the probe pulses that fall within the scanned window.
   The scan stops at the first match. If the probe's first chunk is not
   found, its last chunk with pulses and then a middle chunk are tried.
3. To measure clock drift over the whole epoch, one more chunk is read near
   the far end of the overlap of the two epochs, together with the matching
   window of the other epoch, and the mapping is fit to the pulses of both
   ends.

CACHING: the pulse times of each chunk read, and the result of each pair, are
cached in memory for the rest of the Python session, so no chunk is read
twice. Call ``ndi_time_syncrule_randomPulses.clearEventCache()`` if the
underlying files change.

MATLAB path: +ndi/+time/+syncrule/randomPulses.m

Python-specific notes:
    Chunk numbers below are 1-based, as in MATLAB, because they appear in the
    chunk-arithmetic formulas and cache keys; arrays indexed by them are
    indexed with ``k - 1``. Pulse-array positions are 0-based.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from ..syncrule_base import ndi_time_syncrule
from ..timemapping import ndi_time_timemapping
from .common_triggers_overlapping_epochs import _matlab_round

# ---------------------------------------------------------------------------
# Channel strings
# ---------------------------------------------------------------------------

_CHANNEL_RE = re.compile(r"([A-Za-z]+)(\d*)(_t[-+]?(?:\d+\.?\d*|\.\d+))?")


class RandomPulsesInvalidChannelError(ValueError):
    """MATLAB error id ``NDI:syncrule:randomPulses:invalidChannel``."""


class RandomPulsesNoLogicalChannelError(ValueError):
    """MATLAB error id ``NDI:syncrule:randomPulses:noLogicalChannel``."""


def _parse_channel(ch_str: str) -> tuple[str, float]:
    """Split a channel string into a channel type and number.

    ``'dep1'`` -> ``('dep', 1)``; ``'aep2_t1.5'`` -> ``('aep_t1.5', 2)``;
    ``'aep_t1.5'`` -> ``('aep_t1.5', nan)`` (no number: first logical
    channel). Raises :class:`RandomPulsesInvalidChannelError` otherwise.
    """
    m = _CHANNEL_RE.fullmatch(str(ch_str))
    if m is None:
        raise RandomPulsesInvalidChannelError(
            f"Invalid channel string '{ch_str}'. Expected a channel type "
            "optionally followed by a channel number and a threshold "
            "(e.g., 'dep1', 'mk1', 'aep2_t1.5', 'aep_t1.5')."
        )
    ch_type = m.group(1) + (m.group(3) or "")
    ch_num: float = float("nan") if m.group(2) == "" else int(m.group(2))
    return ch_type, ch_num


def _getfield(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a dict or an object attribute."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _isempty(x: Any) -> bool:
    return x is None or (isinstance(x, (list, tuple)) and len(x) == 0)


def _daq_name(daqsystem: Any) -> str:
    name = getattr(daqsystem, "name", "")
    return str(name() if callable(name) else name)


def _epochtable_entry(daqsystem: Any, epoch_id: str) -> dict[str, Any] | None:
    et = daqsystem.epochtable()
    for entry in et or []:
        if _getfield(entry, "epoch_id") == epoch_id:
            return entry
    return None


def _first_logical_channel(daqsystem: Any, epochnode: dict[str, Any]) -> int:
    """First channel of DAQSYSTEM in an epoch's probe map.

    Returns the first channel number of the first epochprobemap entry of
    EPOCHNODE whose devicestring names DAQSYSTEM. The probe map is taken from
    ``epochnode['epochprobemap']`` if present, otherwise from DAQSYSTEM's
    epoch table.
    """
    from ...daq.daqsystemstring import ndi_daq_daqsystemstring

    epm = epochnode.get("epochprobemap")
    if epm is None or (isinstance(epm, (list, tuple)) and len(epm) == 0):
        entry = _epochtable_entry(daqsystem, epochnode.get("epoch_id", ""))
        epm = _getfield(entry, "epochprobemap") if entry is not None else None
    if epm is None:
        epm = []
    elif not isinstance(epm, (list, tuple)):
        epm = [epm]

    name = _daq_name(daqsystem)
    for entry in epm:
        devstr = str(_getfield(entry, "devicestring", "") or "")
        colon = devstr.find(":")
        if colon < 0 or devstr[:colon].strip() != name:
            continue
        chans = ndi_daq_daqsystemstring.parse(devstr).channellist
        if chans:
            return int(chans[0])
    raise RandomPulsesNoLogicalChannelError(
        f"Epoch {epochnode.get('epoch_id', '')} of {name} has no epochprobemap "
        f"entry naming {name}, so its first logical channel is not defined."
    )


# ---------------------------------------------------------------------------
# Pulse cache (MATLAB: the persistent containers.Map in pulse_cache)
# ---------------------------------------------------------------------------

_PULSE_CACHE: dict[str, Any] = {}


def _epochnode_files(epochnode: dict[str, Any]) -> list[str]:
    """The files underlying an epoch node."""
    ue = epochnode.get("underlying_epochs")
    if isinstance(ue, (list, tuple)):
        ue = ue[0] if ue else None
    if ue is None:
        return []
    u = _getfield(ue, "underlying")
    if isinstance(u, str):
        return [u]
    if isinstance(u, (list, tuple)):
        return [str(x) for x in u]
    return []


def _epoch_range(daqsystem: Any, epochnode: dict[str, Any]) -> tuple[float, float]:
    """``(t0, t1)`` of an epoch in its epoch clock, or ``(-inf, inf)`` if unknown."""
    t = epochnode.get("t0_t1")
    if t is None or (hasattr(t, "__len__") and len(t) == 0):
        try:
            entry = _epochtable_entry(daqsystem, epochnode.get("epoch_id", ""))
            t = _getfield(entry, "t0_t1") if entry is not None else None
        except Exception:
            t = None
    if isinstance(t, (list, tuple)) and t and isinstance(t[0], (list, tuple, np.ndarray)):
        t = t[0]
    try:
        arr = np.asarray(t, dtype=float).ravel()
    except (TypeError, ValueError):
        return (-math.inf, math.inf)
    if arr.size == 2 and np.all(np.isfinite(arr)) and arr[1] > arr[0]:
        return (float(arr[0]), float(arr[1]))
    return (-math.inf, math.inf)


def _make_side(
    daqsystem: Any,
    epochnode: dict[str, Any],
    ch_type: str,
    ch_num: int,
    ch_str: str,
    chunk_duration: float,
) -> dict[str, Any]:
    """Describe one epoch's sync channel for chunked reading."""
    rng = _epoch_range(daqsystem, epochnode)
    if all(math.isfinite(v) for v in rng):
        nchunks = max(1, math.ceil((rng[1] - rng[0]) / chunk_duration))
    else:
        nchunks = 1  # unknown extent: read the whole epoch at once
    epoch_id = str(epochnode.get("epoch_id", ""))
    key = "#".join(
        [
            _daq_name(daqsystem),
            epoch_id,
            str(ch_str),
            f"{int(ch_num):d}",
            "|".join(_epochnode_files(epochnode)),
        ]
    )
    return {
        "daqsystem": daqsystem,
        "epoch_id": epoch_id,
        "type": ch_type,
        "ch": ch_num,
        "chunk": float(chunk_duration),
        "range": rng,
        "nchunks": nchunks,
        "key": key,
    }


def _read_chunk(side: dict[str, Any], k: int) -> np.ndarray:
    """Pulse times in chunk K (1-based) of an epoch (cached).

    Chunk K covers ``[t0+(K-1)*C, t0+K*C)`` of the epoch (the last chunk runs
    to the end of the epoch). A little extra is read before the chunk so that
    an edge right at its start is detected.
    """
    key = f"{side['key']}#chunk{side['chunk']:g}#{k}"
    if key in _PULSE_CACHE:
        return _PULSE_CACHE[key]
    r = side["range"]
    if side["nchunks"] == 1 and not all(math.isfinite(v) for v in r):
        a, b, r0, r1 = -math.inf, math.inf, -math.inf, math.inf
    else:
        pad = 0.05
        a = r[0] + (k - 1) * side["chunk"]
        b = min(r[1], r[0] + k * side["chunk"])
        r0 = max(r[0], a - pad)
        r1 = b
        if k == side["nchunks"]:
            b = math.inf  # keep everything up to the end of the epoch
    ts, _ = side["daqsystem"].readevents([side["type"]], side["ch"], side["epoch_id"], r0, r1)
    if isinstance(ts, (list, tuple)):
        ts = ts[0] if len(ts) else np.array([])
    ts = np.asarray(ts if ts is not None else [], dtype=float).ravel()
    T = np.sort(ts[(ts >= a) & (ts < b)])
    _PULSE_CACHE[key] = T
    return T


def _read_window(side: dict[str, Any], x: float, y: float) -> np.ndarray:
    """Pulse times of an epoch within ``[x, y]`` (reads the chunks needed)."""
    if side["nchunks"] == 1:
        ks = [1]
    else:
        k0 = math.floor((x - side["range"][0]) / side["chunk"]) + 1
        k1 = math.floor((y - side["range"][0]) / side["chunk"]) + 1
        ks = list(range(max(1, k0), min(side["nchunks"], k1) + 1))
    parts = [_read_chunk(side, k) for k in ks]
    T = np.concatenate(parts) if parts else np.zeros(0)
    return T[(T >= x) & (T <= y)]


def _cached_match(side1: dict[str, Any], side2: dict[str, Any]) -> tuple[float, float]:
    """Mapping ``t1 = shift + scale * t2`` for a pair of epochs (cached)."""
    key = f"match#{side1['key']}##{side2['key']}#{side1['chunk']:g}"
    if key in _PULSE_CACHE:
        return _PULSE_CACHE[key]
    result = _chunked_match(side1, side2)
    _PULSE_CACHE[key] = result
    return result


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

_MATCH_OPTIONS = {
    "fSize": 4,  # intervals per fingerprint
    "hashTolerance": 0.002,  # s, interval quantization for fingerprints
    "matchTolerance": 0.005,  # s, max residual of a matched pulse
    "minProbePulses": 50,
    "minMatches": 20,
    "minFraction": 0.9,
    "maxSeeds": 50,
    "maxScaleError": 0.01,  # clocks must agree to within 1%
}


def _chunked_match(side1: dict[str, Any], side2: dict[str, Any]) -> tuple[float, float]:
    """Find ``t1 = shift + scale * t2``, reading as little as possible."""
    nan = (float("nan"), float("nan"))
    opts = _MATCH_OPTIONS

    # the shorter epoch is the probe (P); the other is the target (Tg)
    d1 = side1["range"][1] - side1["range"][0]
    d2 = side2["range"][1] - side2["range"][0]
    if not (d2 > d1):  # side 2 is shorter or equal (or extents unknown)
        P, Tg, probe_is_side2 = side2, side1, True
    else:
        P, Tg, probe_is_side2 = side1, side2, False

    # 1-2. take a set of probe pulses and scan the target for them. The first
    # chunk with pulses is tried first; if the recordings started far apart it
    # may not overlap the target, so the last and then a middle chunk are tried.
    n = P["nchunks"]
    starts = [(1, +1), (n, -1), (math.ceil(n / 2), +1)]
    used = np.zeros(n, dtype=bool)
    ok = False
    for k0, direction in starts:
        Pset, kA, kB = _probe_set(P, k0, direction, opts)
        if Pset.size < opts["fSize"] + 2 or np.all(used[kA - 1 : kB]):
            continue
        used[kA - 1 : kB] = True
        ok, a, b, p_in, t_in = _scan_target(Tg, Pset, opts)
        if ok:
            break
    if not ok:
        return nan

    # 3. refine with pulses near the far end of the overlap
    if n > 1 and all(math.isfinite(v) for v in P["range"]):
        lo_p, hi_p = P["range"]
        if all(math.isfinite(v) for v in Tg["range"]):
            lo_p = max(lo_p, (Tg["range"][0] - b) / a)
            hi_p = min(hi_p, (Tg["range"][1] - b) / a)
        d_lo = Pset[0] - lo_p
        d_hi = hi_p - Pset[-1]
        k_lo = max(1, math.floor((lo_p - P["range"][0]) / P["chunk"]) + 1)
        k_hi = min(n, math.floor((hi_p - P["range"][0]) / P["chunk"]) + 1)
        if d_hi >= d_lo:
            far_chunks = list(range(k_hi, kB, -1))  # from the end of the overlap inward
        else:
            far_chunks = list(range(k_lo, kA))  # from the start of the overlap inward
        if max(d_lo, d_hi) < P["chunk"]:
            far_chunks = []  # the probe already spans the overlap
        for kf in far_chunks:
            Pfar = _read_chunk(P, kf)
            Pfar = Pfar[(Pfar >= lo_p) & (Pfar <= hi_p)]
            if Pfar.size < opts["fSize"] + 2:
                continue
            dist = max(abs(Pfar[-1] - Pset[0]), abs(Pset[-1] - Pfar[0]))
            margin = 1 + 2e-4 * dist
            Tfar = _read_window(Tg, a * Pfar[0] + b - margin, a * Pfar[-1] + b + margin)
            if Tfar.size < opts["fSize"] + 2:
                continue
            ok_far, _, _, p_in_far, t_in_far = _match_trains(Tfar, Pfar, opts)
            if not ok_far:
                continue
            p_all = np.concatenate([p_in, p_in_far])
            t_all = np.concatenate([t_in, t_in_far])
            c = np.polyfit(p_all, t_all, 1)
            if np.all(np.abs(np.polyval(c, p_all) - t_all) < opts["matchTolerance"]):
                a, b = float(c[0]), float(c[1])
            break

    # t_T = a * t_P + b  ->  t1 = shift + scale * t2
    if probe_is_side2:
        return float(b), float(a)
    return float(-b / a), float(1.0 / a)


def _probe_set(
    P: dict[str, Any], k0: int, direction: int, opts: dict[str, Any]
) -> tuple[np.ndarray, int, int]:
    """Probe pulses starting at chunk K0.

    Moves from chunk K0 in DIRECTION (+1 or -1) to the first chunk with
    pulses, then adds chunks in the same direction until there are at least
    ``minProbePulses`` pulses. ``kA..kB`` are the (1-based) chunks used.
    """
    parts: list[np.ndarray] = []
    count = 0
    kA = kB = k = k0
    started = False
    while 1 <= k <= P["nchunks"]:
        c = _read_chunk(P, k)
        if not started and c.size == 0:
            k += direction  # skip chunks without pulses
            continue
        if not started:
            started = True
            kA = kB = k
        parts.append(c)
        count += c.size
        kA, kB = min(kA, k), max(kB, k)
        if count >= opts["minProbePulses"]:
            break
        k += direction
    Pset = np.sort(np.concatenate(parts)) if parts else np.zeros(0)
    return Pset, kA, kB


def _scan_target(Tg: dict[str, Any], Pset: np.ndarray, opts: dict[str, Any]):
    """Look for PSET in the target, two adjacent chunks at a time."""
    result = (False, float("nan"), float("nan"), np.zeros(0), np.zeros(0))
    prev = np.zeros(0)
    for j in range(1, Tg["nchunks"] + 1):
        this = _read_chunk(Tg, j)
        Twin = np.concatenate([prev, this])
        prev = this
        if Twin.size < opts["fSize"] + 2:
            continue
        result = _match_trains(Twin, Pset, opts)
        if result[0]:
            return result
    return result


def _fingerprint_keys(t: np.ndarray, opts: dict[str, Any]) -> np.ndarray:
    """One integer key per run of ``fSize`` quantized intervals."""
    B = 4096  # 4 intervals of 12 bits each
    q = np.minimum(_matlab_round(np.diff(t) / opts["hashTolerance"]), B - 1).astype(np.int64)
    n = q.size - opts["fSize"] + 1
    keys = np.zeros(max(n, 0), dtype=np.int64)
    for i in range(opts["fSize"]):
        keys += q[i : i + n] * (B**i)
    return keys


def _match_trains(T: np.ndarray, P: np.ndarray, opts: dict[str, Any]):
    """Find ``T = a*P + b`` from matching interval fingerprints.

    Returns ``(ok, a, b, p_in, t_in)``; ``ok`` is True only for a match that
    lines up at least ``minMatches`` pulses and ``minFraction`` of the P
    pulses that fall within the span of T. ``p_in``/``t_in`` are the matched
    pulse pairs.
    """
    fail = (False, float("nan"), float("nan"), np.zeros(0), np.zeros(0))
    T = np.unique(np.asarray(T, dtype=float).ravel())
    P = np.unique(np.asarray(P, dtype=float).ravel())
    f = opts["fSize"]
    if T.size < f + 2 or P.size < f + 2:
        return fail
    kT = _fingerprint_keys(T, opts)
    kP = _fingerprint_keys(P, opts)
    first_in_T: dict[int, int] = {}
    for idx, key in enumerate(kT.tolist()):
        first_in_T.setdefault(key, idx)  # ismember: lowest index
    seeds_p = [i for i, key in enumerate(kP.tolist()) if key in first_in_T]
    seeds_t = [first_in_T[int(kP[i])] for i in seeds_p]
    if len(seeds_p) > opts["maxSeeds"]:
        pick = np.unique(_matlab_round(np.linspace(1, len(seeds_p), opts["maxSeeds"])))
        pick = pick.astype(int) - 1
        seeds_p = [seeds_p[i] for i in pick]
        seeds_t = [seeds_t[i] for i in pick]
    for iP, iT in zip(seeds_p, seeds_t):
        result = _grow_fit(T, P, iT, iP, opts)
        if result[0]:
            return result
    return fail


def _grow_fit(T: np.ndarray, P: np.ndarray, iT: int, iP: int, opts: dict[str, Any]):
    """Grow a fingerprint seed into a fit over all of P, then verify."""
    f = opts["fSize"]
    c = np.polyfit(P[iP : iP + f + 1], T[iT : iT + f + 1], 1)
    a, b = float(c[0]), float(c[1])
    fail = (False, a, b, np.zeros(0), np.zeros(0))
    if abs(a - 1) > opts["maxScaleError"]:
        return fail
    p_seed = P[iP]
    span = max(P[-1] - p_seed, p_seed - P[0])
    W = 5.0
    while True:
        Ps = P[np.abs(P - p_seed) <= W]
        res, j = _nearest_residual(T, a * Ps + b)
        inl = np.abs(res) < opts["matchTolerance"]
        if np.count_nonzero(inl) < f + 1:
            return (False, a, b, np.zeros(0), np.zeros(0))
        c = np.polyfit(Ps[inl], T[j[inl]], 1)
        a, b = float(c[0]), float(c[1])
        if abs(a - 1) > opts["maxScaleError"]:
            return (False, a, b, np.zeros(0), np.zeros(0))
        if W >= span:
            break
        W = 2 * W
    # verify over the part of P that falls within the span of T
    pred = a * P + b
    within = (pred >= T[0] - opts["matchTolerance"]) & (pred <= T[-1] + opts["matchTolerance"])
    Pw = P[within]
    res, j = _nearest_residual(T, a * Pw + b)
    inl = np.abs(res) < opts["matchTolerance"]
    n_in = int(np.count_nonzero(inl))
    if n_in >= opts["minMatches"] and n_in >= opts["minFraction"] * Pw.size:
        return (True, a, b, Pw[inl], T[j[inl]])
    return (False, a, b, np.zeros(0), np.zeros(0))


def _nearest_residual(T: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residual from each X to the nearest pulse in sorted T, and its index."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    right = np.clip(np.searchsorted(T, x), 0, T.size - 1)
    left = np.clip(right - 1, 0, T.size - 1)
    # interp1 'nearest' rounds a tie to the higher index
    j = np.where(np.abs(x - T[left]) < np.abs(T[right] - x), left, right)
    return x - T[j], j


# ---------------------------------------------------------------------------
# ndi.time.fun.syncRandomTriggers (separate MATLAB function, ported here)
# ---------------------------------------------------------------------------


def _run_hash_sync(
    target: np.ndarray,
    prober: np.ndarray,
    alignment_tolerance: float,
    fingerprint_size: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Hash target intervals, probe with prober intervals in random order.

    Returns ``(shift, scale)`` such that ``target = shift + scale * prober``,
    or ``(nan, nan)`` when no candidate passes the secondary pulse check.

    Mirrors ``runHashSync`` in ``+ndi/+time/+fun/syncRandomTriggers.m``.
    """
    tol = alignment_tolerance
    f_size = fingerprint_size

    # Quantize target intervals into buckets of width `tol`. `_matlab_round`
    # (half-away-from-zero) matches MATLAB's default `round`, so that halves
    # land in the same bucket on both sides.
    q_target = _matlab_round(np.diff(target) / tol).astype(np.int64)
    fingerprints: dict[tuple[int, ...], int] = {}
    for i in range(len(q_target) - f_size + 1):
        key = tuple(int(v) for v in q_target[i : i + f_size])
        # MATLAB's `if ~isKey`: keep the FIRST occurrence, ignore later ones.
        if key not in fingerprints:
            fingerprints[key] = i

    q_prober = _matlab_round(np.diff(prober) / tol).astype(np.int64)
    num_probes = len(q_prober) - f_size + 1
    if num_probes <= 0:
        return float("nan"), float("nan")

    # Randomized probe order so overlap is found in O(1) expected time no
    # matter where in the recording it sits. `rng.permutation` is MATLAB's
    # `randperm` for our purposes here.
    search_order = rng.permutation(num_probes)

    for i in search_order:
        i = int(i)
        key = tuple(int(v) for v in q_prober[i : i + f_size])
        idx_target = fingerprints.get(key)
        if idx_target is None:
            continue

        # A fingerprint of `f_size` intervals spans `f_size + 1` pulses.
        p_target = target[idx_target : idx_target + f_size + 1]
        p_prober = prober[i : i + f_size + 1]

        # polyfit(prober, target, 1) -> target = scale * prober + shift.
        seed_model = np.polyfit(p_prober, p_target, 1)
        scale = float(seed_model[0])
        shift = float(seed_model[1])

        # Verification: check one pulse beyond the fingerprint on each side.
        # A coincidental interval match still fails this if the clocks are
        # not actually aligned. `continue` lets the search try the next
        # candidate rather than committing to the coincidence.
        if (i + f_size + 1 < len(prober)) and (idx_target + f_size + 1 < len(target)):
            test_p_prob = float(prober[i + f_size + 1])
            test_p_target = float(target[idx_target + f_size + 1])
            predicted = scale * test_p_prob + shift
            if abs(test_p_target - predicted) > tol:
                continue

        return shift, scale

    return float("nan"), float("nan")


def _sync_random_triggers(
    t1: np.ndarray,
    t2: np.ndarray,
    alignment_tolerance: float = 0.002,
    fingerprint_size: int = 4,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Synchronize two clocks that recorded a common random pulse sequence.

    MATLAB counterpart: ``ndi.time.fun.syncRandomTriggers``. Returns
    ``(shift, scale)`` such that ``t1 = shift + scale * t2``. **Returns
    ``(nan, nan)`` when no candidate alignment validates** -- that is
    MATLAB's failure contract, and callers must check.

    The algorithm hashes interval fingerprints from the longer recording,
    probes them in randomized order with fingerprints from the shorter one,
    and validates each hit with a secondary pulse check before committing.
    A coincidental interval match is discarded and the search continues, so
    a wrong candidate does not commit -- unlike a single-shot argmax on the
    inter-pulse-interval cross-correlation.

    Args:
        t1: Pulse times (seconds) from device 1.
        t2: Pulse times (seconds) from device 2.
        alignment_tolerance: Maximum jitter (s) allowed between clocks to
            consider two pulses a match. Also the quantization bucket width.
            Default 2 ms, matching MATLAB.
        fingerprint_size: Number of intervals per hash key. Default 4.
        rng: Optional numpy Generator used for the probe permutation. Tests
            inject one for reproducibility; production callers leave it None.
    """
    t1 = np.asarray(t1, dtype=float).ravel()
    t2 = np.asarray(t2, dtype=float).ravel()

    f_size = fingerprint_size

    # Not enough pulses to form a single fingerprint on both sides.
    if len(t1) <= f_size or len(t2) <= f_size:
        return float("nan"), float("nan")

    if rng is None:
        rng = np.random.default_rng()

    # Hash the LONGER recording so the shorter one probes into a denser map.
    # `dur = max - min` rather than `len(t)` because partial-overlap
    # recordings have their pulse counts skewed by which run started earlier.
    dur1 = float(np.max(t1) - np.min(t1))
    dur2 = float(np.max(t2) - np.min(t2))

    if dur1 >= dur2:
        # target = t1, prober = t2 -> t1 = shift + scale * t2 (what we want).
        return _run_hash_sync(t1, t2, alignment_tolerance, f_size, rng)

    # target = t2, prober = t1 -> t2 = s_inv + m_inv * t1. Invert:
    # t1 = (-s_inv / m_inv) + (1 / m_inv) * t2.
    s_inv, m_inv = _run_hash_sync(t2, t1, alignment_tolerance, f_size, rng)
    if np.isnan(s_inv) or np.isnan(m_inv) or m_inv == 0:
        return float("nan"), float("nan")
    return -s_inv / m_inv, 1.0 / m_inv


class ndi_time_syncrule_randomPulses(ndi_time_syncrule):
    """
    Synchronization rule based on random pulse sequences on a shared channel.

    See the module docstring for the channel strings, the first-logical-
    channel lookup, chunked reading and caching.

    Parameters:
        daqsystem1_name (str): Name of the first DAQ system.
        daqsystem2_name (str): Name of the second DAQ system.
        daqsystem_ch1 (str): Channel to read on DAQ system 1 (e.g., 'dep1').
        daqsystem_ch2 (str): Channel to read on DAQ system 2 (e.g., 'mk1',
            'aep2_t1.5' for analog input 2 at 1.5 V, or 'aep_t1.5' for the
            first logical channel).
        epochclocktype (str): The epoch clock type to consider.
        errorOnFailure (bool): If True, raise on failure.
        chunkDuration (float): Optional. Seconds of data read at a time
            (default 600).

    Example:
        >>> rule = ndi_time_syncrule_randomPulses({
        ...     'daqsystem1_name': 'daq1',
        ...     'daqsystem2_name': 'daq2',
        ...     'daqsystem_ch1': 'dep1',
        ...     'daqsystem_ch2': 'mk1',
        ...     'epochclocktype': 'dev_local_time',
        ...     'errorOnFailure': True,
        ... })
    """

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        identifier: str | None = None,
    ):
        if parameters is None:
            parameters = {
                "daqsystem1_name": "",
                "daqsystem2_name": "",
                "daqsystem_ch1": "",
                "daqsystem_ch2": "",
                "epochclocktype": "dev_local_time",
                "errorOnFailure": True,
                "chunkDuration": 600,
            }
        super().__init__(parameters, identifier)

    def is_valid_parameters(self, parameters: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(parameters, dict):
            return False, "Parameters must be a dictionary"

        required_fields = [
            "daqsystem1_name",
            "daqsystem2_name",
            "daqsystem_ch1",
            "daqsystem_ch2",
            "epochclocktype",
            "errorOnFailure",
        ]
        for field in required_fields:
            if field not in parameters:
                return False, f"Missing required field: {field}"

        for field in [
            "daqsystem1_name",
            "daqsystem2_name",
            "daqsystem_ch1",
            "daqsystem_ch2",
            "epochclocktype",
        ]:
            if not isinstance(parameters[field], str):
                return (
                    False,
                    "daqsystem names, channels, and epochclocktype must be strings.",
                )

        # channels may be left empty in a default object, but if given they
        # must be valid channel strings
        for ch in (parameters["daqsystem_ch1"], parameters["daqsystem_ch2"]):
            if ch:
                try:
                    _parse_channel(ch)
                except RandomPulsesInvalidChannelError as e:
                    return False, str(e)

        if not isinstance(parameters["errorOnFailure"], (bool, int, float, np.number)):
            return False, "errorOnFailure must be logical or numeric (0/1)."

        if "chunkDuration" in parameters:
            c = parameters["chunkDuration"]
            if (
                isinstance(c, bool)
                or not isinstance(c, (int, float, np.number))
                or not math.isfinite(float(c))
                or c <= 0
            ):
                return False, "chunkDuration must be a positive number of seconds."

        return True, ""

    def eligible_epochsets(self) -> list[str]:
        """Return eligible epochset class names."""
        return ["ndi.daq.system.mfdaq"]

    def ineligible_epochsets(self) -> list[str]:
        """Return ineligible epochset class names."""
        base_ineligible = super().ineligible_epochsets()
        return base_ineligible + [
            "ndi.epoch.epochset",
            "ndi.epoch.epochset.param",
            "ndi.file.navigator",
        ]

    @staticmethod
    def clearEventCache() -> None:
        """Clear the in-memory cache of pulse times and pair results.

        MATLAB equivalent: ``ndi.time.syncrule.randomPulses.clearEventCache``.
        Call this if the files underlying an epoch change during a session.
        """
        _PULSE_CACHE.clear()

    @staticmethod
    def parseChannel(ch_str: str) -> tuple[str, float]:
        """Split a channel string into a channel type and number.

        MATLAB equivalent: ``ndi.time.syncrule.randomPulses.parseChannel``.

        Examples:
            'dep1'      -> ('dep', 1)
            'mk2'       -> ('mk', 2)
            'aep2_t1.5' -> ('aep_t1.5', 2)
            'aep_t1.5'  -> ('aep_t1.5', nan)  (first logical channel)
        """
        return _parse_channel(ch_str)

    def apply(
        self,
        epochnode_a: dict[str, Any],
        epochnode_b: dict[str, Any],
        daqsystem_a: Any = None,
    ) -> tuple[float | None, ndi_time_timemapping | None]:
        """
        Apply the sync rule to obtain a cost and mapping between two epoch nodes.

        Args:
            epochnode_a: First epoch node dict.
            epochnode_b: Second epoch node dict.
            daqsystem_a: The ndi.daq.system corresponding to epochnode_a.

        Returns:
            Tuple of (cost, mapping) or (None, None) if no sync possible.
        """
        p = self._parameters

        # 1. Verify epochnodes match the configured DAQ system pair
        name_a = epochnode_a.get("objectname", "")
        name_b = epochnode_b.get("objectname", "")

        node_a_is_1 = name_a == p["daqsystem1_name"]
        node_a_is_2 = name_a == p["daqsystem2_name"]
        node_b_is_1 = name_b == p["daqsystem1_name"]
        node_b_is_2 = name_b == p["daqsystem2_name"]

        if not ((node_a_is_1 and node_b_is_2) or (node_a_is_2 and node_b_is_1)):
            return None, None

        # Check epoch clock type
        clock_type_a = _getfield(epochnode_a.get("epoch_clock", {}), "type", "")
        clock_type_b = _getfield(epochnode_b.get("epoch_clock", {}), "type", "")
        if clock_type_a != p["epochclocktype"] or clock_type_b != p["epochclocktype"]:
            return None, None

        # Assign roles
        if node_a_is_1:
            daqsystem1 = daqsystem_a
            session = getattr(daqsystem1, "session", None)
            if session is None:
                return None, None
            daqsystem2 = session.daqsystem_load(name="^" + re.escape(p["daqsystem2_name"]) + "$")
            epochnode_1, epochnode_2 = epochnode_a, epochnode_b
        else:
            daqsystem2 = daqsystem_a
            session = getattr(daqsystem2, "session", None)
            if session is None:
                return None, None
            daqsystem1 = session.daqsystem_load(name="^" + re.escape(p["daqsystem1_name"]) + "$")
            epochnode_1, epochnode_2 = epochnode_b, epochnode_a

        if _isempty(daqsystem1) or _isempty(daqsystem2):
            if p.get("errorOnFailure", True):
                raise RuntimeError("Could not load both DAQ systems.")
            return None, None

        if isinstance(daqsystem1, list):
            daqsystem1 = daqsystem1[0]
        if isinstance(daqsystem2, list):
            daqsystem2 = daqsystem2[0]

        # 2. Check for existing syncrule_mapping in database
        try:
            from ndi.query import ndi_query

            q_existing = (
                ndi_query("").isa("syncrule_mapping")
                & ndi_query(
                    "syncrule_mapping.epochnode_a.epoch_id",
                    "exact_string",
                    epochnode_a.get("epoch_id", ""),
                )
                & ndi_query(
                    "syncrule_mapping.epochnode_b.epoch_id",
                    "exact_string",
                    epochnode_b.get("epoch_id", ""),
                )
                & ndi_query(
                    "syncrule_mapping.epochnode_a.objectname",
                    "exact_string",
                    name_a,
                )
                & ndi_query(
                    "syncrule_mapping.epochnode_b.objectname",
                    "exact_string",
                    name_b,
                )
            )
            existing_docs = session.database_search(q_existing)
            if existing_docs:
                doc = existing_docs[0]
                props = doc.document_properties
                sm = props.get("syncrule_mapping", {})
                cost = sm.get("cost", 1.0)
                mapping = ndi_time_timemapping(sm.get("mapping", [1, 0]))
                return cost, mapping
        except Exception:
            pass  # No cached mapping, compute fresh

        try:
            # 3. Read triggers (cached per DAQ system, epoch, and channel);
            # a channel without a number is resolved through the epoch's
            # probe map
            type1, ch1 = _parse_channel(p["daqsystem_ch1"])
            type2, ch2 = _parse_channel(p["daqsystem_ch2"])
            if isinstance(ch1, float) and math.isnan(ch1):
                ch1 = _first_logical_channel(daqsystem1, epochnode_1)
            if isinstance(ch2, float) and math.isnan(ch2):
                ch2 = _first_logical_channel(daqsystem2, epochnode_2)

            chunk_duration = 600.0
            if p.get("chunkDuration") is not None:
                chunk_duration = float(p["chunkDuration"])
            side1 = _make_side(
                daqsystem1, epochnode_1, type1, ch1, p["daqsystem_ch1"], chunk_duration
            )
            side2 = _make_side(
                daqsystem2, epochnode_2, type2, ch2, p["daqsystem_ch2"], chunk_duration
            )

            # 4. Compute mapping (read in chunks; cached per pair):
            # t1 = shift + scale * t2
            shift, scale = _cached_match(side1, side2)

            if np.isnan(shift) or np.isnan(scale):
                if p.get("errorOnFailure", True):
                    raise ValueError("Could not find random pulse match.")
                return None, None

            if node_a_is_1:
                # Want A->B, i.e. T1->T2: T2 = (T1 - shift) / scale
                mapping = ndi_time_timemapping([1.0 / scale, -shift / scale])
            else:
                # Want A->B, i.e. T2->T1: T1 = scale * T2 + shift
                mapping = ndi_time_timemapping([scale, shift])

            return 1.0, mapping

        except Exception:
            if p.get("errorOnFailure", True):
                raise
            return None, None
