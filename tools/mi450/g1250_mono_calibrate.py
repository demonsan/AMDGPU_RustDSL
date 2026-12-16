"""Offline-importable BM128 W16 diagnostics. No profile, placement or Mono dispatch."""

import ctypes
import hashlib
import importlib.util
import linecache
from numbers import Integral
from pathlib import Path
from threading import Lock
from types import ModuleType


_spec = importlib.util.spec_from_file_location("g1250_mono_queue", Path(__file__).with_name("g1250_mono_queue.py"))
queue = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(queue)
CalibrationUnavailable = queue.CalibrationUnavailable

# ROCm/aiter (MIT), aiter/ops/flydsl/kernels/iod_loc_probe.py
# 9dc743fd25b3f2514d78e5761055db91982e1af0
_PROBE_SHA256 = "13b569271edc3bb46148fff66c585dbcc9951585533b29dadd9dba0ec8554891"


class _ObserverArgs(ctypes.Structure):
    _fields_ = [("slots", ctypes.c_void_p), ("status", ctypes.c_void_p),
                ("groups", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 67)]


def load_observer(path):
    """Bind the caller's prebuilt gfx1250 library; never build or launch here."""
    lib = ctypes.CDLL(str(Path(path).resolve()))
    lib.mono_observe_lookup.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.mono_observe_lookup.restype = ctypes.c_int
    lib.mono_observe.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_ObserverArgs),
                                 ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
    lib.mono_observe.restype = ctypes.c_int
    return lib


def _check_device(torch, device):
    if not isinstance(device, torch.device) or device.type != "cuda" or device.index != torch.cuda.current_device():
        raise ValueError("expected an indexed torch.device matching the current CUDA device")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("diagnostics must start outside capture")


def _decode(groups, slots, status):
    if groups not in (16, 256) or len(slots) != groups:
        raise RuntimeError("invalid observer buffer size")
    bits = []
    bad_coords = bad_shape = 0
    for i, slot in enumerate(slots):
        if len(slot) != 4 or any(type(x) is not int for x in slot):
            raise RuntimeError("invalid observer record")
        hits, c, raw6, observation = slot
        if hits != 1:
            continue
        if (c, raw6 & 15) != divmod(i, 16):
            bad_coords += 1
        if (raw6 >> 12) & 15 != 15:  # TTMP6[15:12] = nwg_x - 1
            bad_shape += 1
        bits.append((observation >> 18) & 1)
    if status != [groups, 0, 0] or len(bits) != groups or bad_coords or bad_shape:
        raise RuntimeError(f"observer status (arrivals, coordinate errors, timeouts)={status}; "
                           f"1-hit slots={len(bits)}/{groups}, invalid coordinates={bad_coords}, "
                           f"invalid cluster shape={bad_shape}")
    for i in range(0, groups, 16):
        if len(set(bits[i:i + 16])) != 1:
            raise CalibrationUnavailable(f"no single bit-18 domain for cluster {i // 16}")
    return bits[::16]


def _stable_slots(rows):
    return sum(len(set(column)) == 1 for column in zip(*rows, strict=True))


def _assess(direct, replay):
    """Internal reduction of this call's checked samples, never imported evidence."""
    report = {}
    for path, rows in (("direct", direct), ("replay", replay)):
        if len(rows) < 4 or any(len(row) != 16 or any(type(x) is not int or x not in (0, 1) for x in row)
                                for row in rows):
            raise CalibrationUnavailable(f"incomplete or invalid {path} samples")
        stable = _stable_slots(rows)
        info = report[path] = dict(labels=rows, stable_slots=stable, fit=None)
        if stable == 16:
            try:
                info["fit"] = queue.fit_route(rows[0])
            except CalibrationUnavailable as exc:
                info["reason"] = str(exc)
    report["stable_slots"] = _stable_slots(direct + replay)
    if report["stable_slots"] != 16 or any(report[path]["fit"] is None for path in ("direct", "replay")):
        error = CalibrationUnavailable("unstable or unrepresentable cluster observations; keep stock")
        error.report = report
        raise error
    report["key"] = report["direct"]["fit"]
    return report


def _predicted_bit(v, c):
    # Frozen before collection: HW_ID2 queue/pipe rotation, b=2, polarity=1.
    t = (4 - (v >> 4) - (v << 2)) & 7
    return (((c + t) & 7) >> 2) ^ 1


def _decode_dynamic(groups, slots, status):
    """Check same-dispatch evidence. A counterexample is not an observer fault."""
    if any(len(slot) != 20 for slot in slots) or any(type(x) is not int for x in status):
        raise RuntimeError("invalid queue observer record")
    labels = _decode(groups, [slot[:4] for slot in slots], status)
    histogram = {}
    wave_mismatches = wg_mismatches = 0
    for i, slot in enumerate(slots):
        c = i // 16
        wrong = 0
        for wave, tag in enumerate(slot[4:]):
            if type(tag) is not int or (tag & ~63) != (wave + 1) << 8:
                raise RuntimeError(f"invalid queue tag at WG {i}, wave {wave}")
            v = tag & 63
            histogram[v] = histogram.get(v, 0) + 1
            if groups == 256:
                wrong += _predicted_bit(v, c) != labels[c]
        wave_mismatches += wrong
        wg_mismatches += wrong != 0

    v = next(iter(histogram)) if len(histogram) == 1 else None
    if groups == 16:
        if v is None:
            raise CalibrationUnavailable("nonuniform HW_ID2 in queue smoke")
        return dict(v=v, labels=labels)

    # Deleting bit 2 ranks the low member of each pair in this order. Only
    # the prediction repeats the low nibble by construction, not the evidence.
    paired = sum(labels) == 8 and all(labels[c] != labels[c ^ 4] for c in range(16))
    observed_f = None
    if paired:
        observed_f = sum(labels[c] << r for r, c in enumerate((0, 1, 2, 3, 8, 9, 10, 11)))
    predicted_f = None
    if v is not None:
        predicted_f = 0x11 * sum(_predicted_bit(v, c) << c for c in range(4))

    reason = None
    if v is None:
        reason = "nonuniform_v"
    elif not paired:
        reason = "not_paired_b2"
    elif wave_mismatches or observed_f != predicted_f:
        reason = "prediction_mismatch"
    record = dict(v=v, labels=labels, predicted_f=predicted_f, observed_f=observed_f,
                  wave_mismatches=wave_mismatches, wg_mismatches=wg_mismatches,
                  decision="counterexample" if reason else "match", reason=reason)
    if v is None:
        record["v_histogram"] = {str(k): count for k, count in histogram.items()}
    return record


def _collect(lib, device, groups, samples, *, dynamic=False, graph_nodes=1):
    import torch

    _check_device(torch, device)
    fn = ctypes.c_void_p()
    rc = lib.mono_observe_lookup(ctypes.pointer(fn))
    if rc:
        raise RuntimeError(f"observer HIP lookup failed: {rc}")
    if not fn.value:
        raise RuntimeError("observer HIP lookup returned a null handle")
    stream = torch.cuda.current_stream(device)
    tags = 16 if dynamic else 0
    decode = _decode_dynamic if dynamic else _decode

    def allocate():
        slots = torch.empty((groups, 4 + tags), dtype=torch.int32, device=device)
        status = torch.empty((3,), dtype=torch.int32, device=device)
        args = _ObserverArgs(slots.data_ptr(), status.data_ptr(), groups)
        args.reserved[0] = tags
        return slots, status, args

    # Own every node's buffers and packed argument through graph.reset().
    nodes = [allocate() for _ in range(graph_nodes)]

    def launch(node):
        slots, status, args = node
        rc = lib.mono_observe(fn, torch.cuda.current_stream(device).cuda_stream,
                              args, ctypes.sizeof(args), slots.numel(), status.numel())
        if rc:
            raise RuntimeError(f"observer HIP launch failed: {rc}")

    def reset(batch):
        for slots, status, _ in batch:
            slots.zero_()
            status.zero_()

    def sample(batch, dispatch):
        reset(batch)
        dispatch()
        stream.synchronize()
        return [decode(groups, slots.tolist(), status.tolist()) for slots, status, _ in batch]

    def direct_sample():
        return sample(nodes[:1], lambda: launch(nodes[0]))[0]

    if groups == 16:
        return direct_sample()
    direct = [direct_sample() for _ in range(samples)]
    reset(nodes)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    # Legacy default streams cannot capture. Only recording uses a side stream
    # in that case; all actual dispatches (including replay) use the caller's.
    capture = torch.cuda.Stream(device=device) if stream == torch.cuda.default_stream(device) else stream
    try:
        with torch.cuda.graph(graph, stream=capture):
            for node in nodes:
                launch(node)
        replay = []
        for i in range(samples):
            for j, row in enumerate(sample(nodes, graph.replay)):
                replay.append(dict(replay=i, node=j, **row) if dynamic else row)
    finally:
        graph.reset()
    if dynamic:
        return dict(direct=[dict(sample=i, **row) for i, row in enumerate(direct)], replay=replay)
    return _assess(direct, replay)


def observe_smoke(lib, device):
    """One direct 16-WG check. Returns one candidate bit in cluster order."""
    return _collect(lib, device, 16, 1)


def observe(lib, device, *, samples=4):
    """Smoke first, then one current stream's full direct and replay diagnostics."""
    if type(samples) is not int or samples < 4:
        raise ValueError("need at least four samples per path")
    observe_smoke(lib, device)
    return _collect(lib, device, 256, samples)


def observe_dynamic_smoke(lib, device):
    """One direct cluster with all 256 wave tags. Not a full-grid predictor test."""
    return _collect(lib, device, 16, 1, dynamic=True)


def observe_dynamic(lib, device, *, samples=8, graph_nodes=1):
    """Untrusted per-dispatch comparisons only; never fit or admit a profile."""
    if type(samples) is not int or not 1 <= samples <= 16:
        raise ValueError("need 1 to 16 samples per path")
    if type(graph_nodes) is not int or graph_nodes not in (1, 16):
        raise ValueError("need 1 or 16 graph nodes")
    smoke = observe_dynamic_smoke(lib, device)
    report = _collect(lib, device, 256, samples, dynamic=True, graph_nodes=graph_nodes)
    return dict(smoke=smoke, **report)


def check_current_path(lib, device, probe_path, *, samples=8):
    """Check viability only, using the pinned probe and the sibling launcher's stores.

    Return before/after observations, never a profile or reusable allocation bits.
    CalibrationUnavailable.report retains the observations collected up to rejection.
    """
    import torch

    report = {}

    def snapshot(when):
        try:
            observation = observe(lib, device, samples=samples)
        except CalibrationUnavailable as exc:
            report[when] = getattr(exc, "report", None)
            raise
        report[when] = observation
        # Require the full requested series, not just a candidate key.
        for path in ("direct", "replay"):
            rows = observation.get(path, {}).get("labels")
            if (not isinstance(rows, list) or len(rows) != samples
                    or any(queue.fit_route(row) != observation.get("key") for row in rows)):
                raise CalibrationUnavailable(f"incomplete or inconsistent {when} {path} samples")
        return observation["key"]

    def checked_store(scratch, pages):
        first = None

        def window_ptr(view):
            if view.device != device or view.nbytes != pages * queue.PAGE:
                raise CalibrationUnavailable(f"invalid {pages}-page probe window")
            return view.data_ptr()

        def read_first(view):
            nonlocal first
            if first is not None:
                raise CalibrationUnavailable(f"duplicate initial {pages}-page probe")
            ptr = window_ptr(view)
            result = probe(view)
            first = view, ptr, queue.probe_bits(result, pages)
            return result

        try:
            store = m.probe_store(device, read_first, scratch=scratch)
        except m.queue.CalibrationUnavailable as exc:
            # The launcher file-imports its own copy of the queue module.
            raise CalibrationUnavailable(str(exc)) from exc
        if first is None:
            raise CalibrationUnavailable(f"missing initial {pages}-page probe")
        view, ptr, bits = first
        if type(store.bits) is not int or store.bits != bits:
            raise CalibrationUnavailable(f"inconsistent initial {pages}-page phases")
        offset = 80 << 20 if scratch else 0
        window = store.data[offset:offset + pages * queue.PAGE] if scratch else store.data
        if (store.data.device != device or store.data.data_ptr() + offset != ptr
                or window_ptr(view) != ptr or window_ptr(window) != ptr):
            raise CalibrationUnavailable(f"{pages}-page probe window changed")
        repeat = queue.probe_bits(probe(window), pages)
        if repeat != bits:
            raise CalibrationUnavailable(f"{pages}-page phases changed")
        return store

    try:
        probe = load_probe(probe_path)
        path = Path(__file__).with_name("g1250_fam_attn_mono.py")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        stream = torch.cuda.current_stream(device)
        before = snapshot("before")
        stores = []  # Keep both allocations live through the final observation.
        for scratch, pages in ((True, 3), (False, 17)):
            stores.append(checked_store(scratch, pages))
        if torch.cuda.current_stream(device) != stream:
            raise CalibrationUnavailable("current stream changed during page probes")
        if snapshot("after") != before:
            raise CalibrationUnavailable("cluster key changed between observations")
    except CalibrationUnavailable as exc:
        exc.report = report
        raise
    return report


def load_probe(path):
    """Return a serial probe_store callback from the separately supplied pinned source."""
    try:
        path = Path(path).resolve()
        source = path.read_bytes()
    except OSError as exc:
        raise CalibrationUnavailable("missing AITER probe source") from exc
    if hashlib.sha256(source).hexdigest() != _PROBE_SHA256:
        raise CalibrationUnavailable("AITER probe SHA256 mismatch")
    package = "aiter.ops.flydsl.kernels"
    module = ModuleType(package + "._mono_iod_loc_probe")
    module.__file__ = str(path)
    module.__package__ = package
    # FlyDSL can inspect function source later. Pin the same bytes for linecache
    # as for compile; no loader, bytecode cache or second path read for this file.
    linecache.cache[str(path)] = (len(source), None, source.decode("utf-8").splitlines(True), str(path))
    try:
        exec(compile(source, str(path), "exec", dont_inherit=True), vars(module))
    except ImportError as exc:
        raise CalibrationUnavailable("AITER probe dependencies unavailable") from exc
    return _PageProbe(module.probe_phase)


class _PageProbe:
    def __init__(self, probe_phase):
        self._probe = probe_phase
        self._lock = Lock()
        self.evidence = []

    def __call__(self, tensor):
        # label_xor is a shared function attribute, not part of the return value.
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("overlapping calls to the same page probe")
        try:
            return self._read(tensor)
        finally:
            self._lock.release()

    def _read(self, tensor):
        import torch

        probe = self._probe
        vars(probe).pop("label_xor", None)
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8 or tensor.ndim != 1
                or not tensor.is_contiguous() or tensor.numel() <= 0 or tensor.numel() % queue.PAGE
                or tensor.data_ptr() <= 0 or tensor.data_ptr() % queue.PAGE):
            raise ValueError("expected a flat contiguous aligned uint8 whole-page window")
        device = tensor.device
        _check_device(torch, device)
        pages = tensor.numel() // queue.PAGE
        # Match the upstream cold read sweep, once per probe, never in a graph.
        torch.empty(1 << 28, dtype=torch.int32, device=device).sum()
        torch.cuda.synchronize(device)
        result = probe(tensor, npass=4)
        torch.cuda.synchronize(device)
        polarity = vars(probe).pop("label_xor", None)
        bits = queue.probe_bits(result, pages)
        if not isinstance(polarity, Integral) or isinstance(polarity, bool) or polarity not in (0, 1):
            raise CalibrationUnavailable("missing or invalid fresh probe_phase.label_xor")
        polarity = int(polarity)
        raw = [(bits >> p) & 1 for p in range(pages)]
        phase = [bit ^ polarity for bit in raw]
        _, weak, agree, rotations = result
        normalized = (phase, weak, agree, rotations)
        queue.probe_bits(normalized, pages)
        if hasattr(agree, "tolist"):
            agree = agree.tolist()
        if hasattr(rotations, "tolist"):
            rotations = rotations.tolist()
        self.evidence.append(dict(raw=raw, label_xor=polarity, phase=phase.copy(), weak=int(weak),
                                  agree=list(map(float, agree)), rotations=rotations))
        return normalized
