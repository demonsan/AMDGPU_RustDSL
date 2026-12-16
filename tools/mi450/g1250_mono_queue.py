"""CPU-only BM128 W16 route, calibration and byte-layout contracts (see aid.rs)."""

import json
from math import prod
from numbers import Integral, Real
from pathlib import Path
from typing import NamedTuple

EXPERIMENTS = ("route", "aid", "gl2", "aid_gl2", "s5", "aid_s5", "kcluster")
PLACED = ("aid", "aid_gl2", "aid_s5")
ROUTED = ("route", *PLACED)
HW_OFFSET = (90 << 20) - 512
HW_WORDS = 65
_HW_ROTATIONS = {0: 0, 1: 4, 16: 7, 32: 6, 48: 5}
PAGE = 2 << 20
GRANULE = 16 << 10
# Logical granule count and first page bit in the selected control word.
LAYOUT = {"W": (2048, 0), "SW": (2, 16), "A": (256, 17), "SA": (8, 19),
          "B_W": (2560, 0), "B_SW": (4, 20)}


class WeightLayout(NamedTuple):
    projection: str
    w: str
    sw: str
    w_shape: tuple
    sw_shape: tuple
    w_kind: str
    sw_kind: str

    @property
    def pages(self):
        return LAYOUT[self.sw_kind][1] + 1  # SW owns the whole final page.

    @property
    def marker(self):
        return f"_{self.projection}_weight_map"

    def views(self, *, linear=False):
        offset = (self.pages - 1) * PAGE
        scale_bytes = prod(self.sw_shape) if linear else LAYOUT[self.sw_kind][0] * GRANULE
        return {self.w: (0, offset), self.sw: (offset, scale_bytes)}


WEIGHT_MODES = {
    "woa_w_hw": WeightLayout("woa", "wo_a_w", "wo_a_s", (8, 64, 256, 16, 16), (8, 32, 128), "W", "SW"),
    "wqb_w_hw": WeightLayout("wqb", "wq_b_w", "wq_b_s", (2048, 80, 16, 16), (1024, 40), "B_W", "B_SW"),
    "wob_w_hw": WeightLayout("wob", "wo_b_w", "wo_b_s", (320, 512, 16, 16), (160, 256), "B_W", "B_SW"),
}
JOINT_MODES = ("joint_hw", "joint_qy_hw")
JOINT_META_OFFSET = (90 << 20) - 2048
JOINT_META_STRIDE = 32
JOINT_SLOTS = 32
HW_MODES = ("route_hw", "aid_hw", *WEIGHT_MODES, "pv_hi_hw", *JOINT_MODES)  # Split API only.


def weight_mode(projection):
    if type(projection) is not str or projection + "_w_hw" not in WEIGHT_MODES:
        raise ValueError("expected projection woa, wqb or wob")
    return projection + "_w_hw"


class CalibrationUnavailable(ValueError):
    """No trusted placement evidence. Not a launch, parity or HIP failure."""


def _rank(c, b):
    return (c & ((1 << b) - 1)) | ((c >> (b + 1)) << b)


def task_cluster(c, b, flips):
    r = _rank(c, b)
    return 8 * (((c >> b) ^ (flips >> r)) & 1) + r


def fit_route(labels):
    if (not isinstance(labels, (list, tuple)) or len(labels) != 16
            or any(type(x) is not int or x not in (0, 1) for x in labels) or sum(labels) != 8):
        raise CalibrationUnavailable("need 16 integer cluster-home bits split 8:8")
    for b in (3, 2, 1, 0):
        side = 1 << b
        if all(labels[c] != labels[c ^ side] for c in range(16)):
            return b, sum(labels[c] << _rank(c, b) for c in range(16) if not c & side)
    raise CalibrationUnavailable("cluster homes cannot be represented by a paired route")


def fit_profile(profile):
    if (not isinstance(profile, dict) or profile.get("schema") != "mono.cluster-home/1"
            or profile.get("basis") != "aiter.probe_phase"):
        raise CalibrationUnavailable("wrong cluster-home schema or phase basis")
    cluster = profile.get("cluster")
    if (cluster != [16, 1, 1] or any(type(n) is not int for n in cluster)
            or type(profile.get("grid")) is not int or profile["grid"] != 256
            or type(profile.get("threads")) is not int or profile["threads"] != 512):
        raise CalibrationUnavailable("profile is not for 256 WG x 512 threads, cluster 16x1x1")
    homes = None
    for path in ("direct", "replay"):
        samples = profile.get(path)
        if not isinstance(samples, list) or len(samples) < 2:
            raise CalibrationUnavailable(f"need at least two {path} samples")
        for row in samples:
            if not isinstance(row, list) or len(row) != 16 or any(type(x) is not int for x in row):
                raise CalibrationUnavailable(f"invalid {path} cluster-home sample")
            if homes is not None and row != homes:
                raise CalibrationUnavailable("unstable or disagreeing direct/replay cluster homes")
            homes = row
    return fit_route(homes)


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _reject_constant(token):
    raise ValueError(f"invalid JSON constant: {token}")


def route_key(mode, path=None, reverse=False):
    if mode in HW_MODES:
        raise ValueError("hardware routing has no profile key")
    if reverse and mode not in PLACED:
        raise ValueError("reverse requires placed weights and scratch")
    if mode not in ROUTED:
        if path is not None:
            raise ValueError("profile requires a routed variant")
        return None
    if path is None:
        if mode == "route":
            return 3, 0  # Identity overhead control, not evidence of locality.
        raise CalibrationUnavailable("missing --aid-profile for this clustered launch path")
    try:
        profile = json.loads(Path(path).read_text(encoding="utf-8"),
                             object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (OSError, ValueError, RecursionError) as exc:
        raise CalibrationUnavailable(f"cannot read cluster-home profile: {exc}") from exc
    b, flips = fit_profile(profile)
    return b, flips ^ (255 if reverse else 0)


def probe_bits(result, pages):
    """Validate AITER's per-allocation result. Page zero is the low bit."""
    if not isinstance(result, (list, tuple)) or len(result) != 4:
        raise CalibrationUnavailable("invalid probe_phase result")
    phase, weak, agreement, _rotations = result
    if not isinstance(weak, Integral) or isinstance(weak, bool) or weak != 0:
        raise CalibrationUnavailable("untrusted probe_phase weak page count")
    # Accept arrays without depending on NumPy. Never flatten a malformed shape.
    if hasattr(phase, "tolist"):
        phase = phase.tolist()
    if hasattr(agreement, "tolist"):
        agreement = agreement.tolist()
    if (not isinstance(phase, (list, tuple)) or len(phase) != pages
            or any(type(x) is not int or x not in (0, 1) for x in phase)):
        raise CalibrationUnavailable(f"expected {pages} page phase bits")
    if (not isinstance(agreement, (list, tuple)) or len(agreement) != 8
            or any(not isinstance(x, Real) or isinstance(x, bool) or not 0.9 <= x <= 1 for x in agreement)):
        raise CalibrationUnavailable("untrusted probe_phase class agreement")
    return sum(bit << i for i, bit in enumerate(phase))


def _weight_map(weight_bits, pages=17):
    if type(weight_bits) is not int or not 0 <= weight_bits < 1 << pages:
        raise ValueError(f"placed weights require {pages} page phases")
    return weight_bits


def _placement_bits(weight_bits, scratch_bits):
    if type(scratch_bits) is not int or not 0 <= scratch_bits < 8:
        raise ValueError("placed kernel requires 17 weight and 3 scratch phases")
    return _weight_map(weight_bits) | (scratch_bits << 17)


def aid_control(mode, key=None, weight_bits=None, scratch_bits=None):
    if mode is not None and mode not in EXPERIMENTS:
        raise ValueError("unknown BM128 experiment")
    phases = 0
    if mode in PLACED:
        phases = _placement_bits(weight_bits, scratch_bits)
    elif weight_bits is not None or scratch_bits is not None:
        raise ValueError("unplaced kernel cannot use placed weights or scratch")
    if mode not in ROUTED:
        if key is not None:
            raise ValueError("unexpected route key")
        return 0
    if key is None:
        raise ValueError("missing route key")
    b, flips = key
    if type(b) is not int or not 0 <= b < 4 or type(flips) is not int or not 0 <= flips < 256:
        raise ValueError("invalid route key")
    return (b << 28) | (flips << 20) | phases


def joint_record(wqb_bits, woa_bits, wob_bits, arena_bits, aux_bits, *, reverse=False, qy=False) -> tuple[int, ...]:
    """Scratch table entry in kernel order. Reverse placement, never routing."""
    if type(reverse) is not bool or type(qy) is not bool:
        raise ValueError("joint direction and Q/Y selection must be boolean")
    fields = (wqb_bits, woa_bits, wob_bits, arena_bits, aux_bits)
    masks = (0x1fffff, 0x1ffff, 0x1fffff, 0xffffffff, 0xff if qy else 7)
    if any(type(bits) is not int or not 0 <= bits <= mask for bits, mask in zip(fields, masks)):
        raise ValueError("invalid joint page phases")
    if reverse:
        fields = tuple(bits ^ mask for bits, mask in zip(fields, masks))
    return (*fields, 0, 0, 0)


def launch_word(mode, key=None, weight_bits=None, scratch_bits=None, *, reverse=False, pv_identity=False, joint_slot=None):
    """Dword at byte 284: legacy control, HW placement, W/SW or PV map, joint slot, or padding."""
    if mode in JOINT_MODES:
        if (key is not None or weight_bits is not None or scratch_bits is not None or pv_identity is not False
                or type(reverse) is not bool or type(joint_slot) is not int or not 0 <= joint_slot < JOINT_SLOTS):
            raise ValueError("joint placement requires only a valid slot and boolean direction")
        return joint_slot
    if joint_slot is not None:
        raise ValueError("only joint placement accepts a joint slot")
    if type(reverse) is not bool or (reverse and mode not in ("aid_hw", "pv_hi_hw") and mode not in WEIGHT_MODES):
        raise ValueError("reverse must be boolean and requires HW placement")
    if type(pv_identity) is not bool or (pv_identity and (mode != "pv_hi_hw" or reverse)):
        raise ValueError("pv_identity must be boolean and requires non-reversed pv_hi_hw")
    if mode not in HW_MODES:
        return aid_control(mode, key, weight_bits, scratch_bits)
    if key is not None:
        raise ValueError("hardware routing cannot use a fixed key")
    if mode == "pv_hi_hw":
        if weight_bits is not None or type(scratch_bits) is not int or not 0 <= scratch_bits <= 0xffff:
            raise ValueError("pv_hi_hw requires original weights and 16 upper PV phases")
        # Pages 16..23 then 32..39. Never reverse the HW route or change the bound phases.
        return (scratch_bits ^ (0xffff if reverse else 0)) | (int(pv_identity) << 16)
    if mode == "route_hw":
        if weight_bits is not None or scratch_bits is not None:
            raise ValueError("route_hw requires unplaced weights and scratch")
        return 0
    if mode in WEIGHT_MODES:
        if scratch_bits is not None:
            raise ValueError(f"{mode} requires linear scratch")
        # Reverse the scatter and lookup together, never the HW task route.
        pages = WEIGHT_MODES[mode].pages
        return _weight_map(weight_bits, pages) ^ ((1 << pages) - 1 if reverse else 0)
    return _placement_bits(weight_bits, scratch_bits) | (int(reverse) << 20)


def validate_hw_history(words):
    """Return the last raw tag and cumulative v keys since scratch was cleared."""
    if (not isinstance(words, (list, tuple)) or len(words) != HW_WORDS
            or any(type(word) is not int for word in words)):
        raise RuntimeError("malformed HW route history; discard batch")
    seen = []
    for v, tag in enumerate(words[1:]):
        if tag == 0:
            continue
        rotation = _HW_ROTATIONS.get(v)
        if rotation is None or tag != 0x400 + 8 * v + rotation:
            raise RuntimeError(f"invalid HW route history at v={v}: {tag}; discard batch")
        seen.append(v)
    if not words[0] or words[0] not in words[1:]:
        raise RuntimeError("missing or unmatched last HW route tag; discard batch")
    return words[0], tuple(seen)


def granule_indices(kind, phases):
    """Physical 16 KiB index for each logical granule; scatter to pack, gather to undo."""
    count, field = LAYOUT[kind]
    out = []
    for g in range(count):
        domain, u = divmod(g, count // 2)
        page, q = divmod(u, 64)
        flag = ((phases >> (field + page)) ^ domain ^ (q >> 2) ^ (q >> 5)) & 1
        out.append(2 * u + flag)
    return out
