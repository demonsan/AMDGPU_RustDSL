"""Split-only measured BM128 W16 placement diagnostic; no profile or fallback."""

from time import perf_counter

import g1250_fam_attn_mono as m
import g1250_mono_calibrate as cal


# Frozen b=2 predictions, checked independently for each full dispatch.
_F = {0: 0x00, 1: 0xFF, 16: 0x11, 32: 0x33, 48: 0x77}
_AID = m.kernel_symbol(128, mode="aid_hw")
_ROUTE_EXP = m.Experiment("route_hw")
_ROUTE = m.kernel_symbol(128, mode=_ROUTE_EXP.mode)


def _check_observation(report):
    smoke = report.get("smoke") if isinstance(report, dict) else None
    if (not isinstance(smoke, dict) or type(smoke.get("v")) is not int or smoke["v"] not in _F
            or smoke.get("labels") not in ([0], [1]) or type(smoke["labels"][0]) is not int):
        raise cal.CalibrationUnavailable("invalid queue smoke")
    for path, count in (("direct", 4), ("replay", 64)):
        rows = report.get(path)
        if not isinstance(rows, list) or len(rows) != count:
            raise cal.CalibrationUnavailable(f"incomplete {path} observation")
        for i, row in enumerate(rows):
            v = row.get("v") if isinstance(row, dict) else None
            if type(v) is not int or v not in _F or "v_histogram" in row:
                raise cal.CalibrationUnavailable(f"unsupported or nonuniform {path} queue at {i}")
            fields = {"sample": i} if path == "direct" else {"replay": i // 16, "node": i % 16}
            fields.update(observed_f=_F[v], predicted_f=_F[v], wave_mismatches=0, wg_mismatches=0)
            labels = [m.queue.task_cluster(c, 2, _F[v]) >> 3 for c in range(16)]
            if (row.get("decision") != "match" or row.get("reason") is not None
                    or any(type(row.get(k)) is not int or row[k] != n for k, n in fields.items())
                    or row.get("labels") != labels or any(type(x) is not int for x in row["labels"])):
                raise cal.CalibrationUnavailable(f"invalid evidence or counterexample at {path} {i}")


def _store(device, probe, scratch, check_stream, evidence, *, weight_pages=17):
    size, offset, pages = m._probe_layout(scratch, weight_pages)
    readings, phases = [], []

    def read(window):
        check_stream()
        if window.device != device:
            raise cal.CalibrationUnavailable("wrong probe device")
        ptr = m._check_placed_view(window, pages * m.queue.PAGE)
        n = len(probe.evidence)
        result = probe(window)
        check_stream()
        bits = m.queue.probe_bits(result, pages)
        if len(probe.evidence) != n + 1:
            raise cal.CalibrationUnavailable("missing fresh page evidence")
        entry = probe.evidence[-1]
        polarity = entry.get("label_xor")
        if type(polarity) is not int or polarity != 1 or entry.get("phase") != result[0]:
            raise cal.CalibrationUnavailable("unverified page phase basis")
        phases.append(dict(phase=entry["phase"].copy(), label_xor=polarity, weak=entry["weak"], agree=entry["agree"]))
        readings.append((window, ptr, bits))
        return result

    options = {} if weight_pages == 17 else {"weight_pages": weight_pages}
    store = m.probe_store(device, read, scratch=scratch, **options)
    if len(readings) != 1 or store.data.device != device:
        raise cal.CalibrationUnavailable("missing or ambiguous initial probe")
    window, ptr, bits = readings[0]
    base = m._check_placed_view(store.data, size)
    if ptr != base + offset or window.data_ptr() != ptr or type(store.bits) is not int or store.bits != bits:
        raise cal.CalibrationUnavailable("probe and live store disagree")
    read(window)
    if readings[1][1:] != (ptr, bits) or window.data_ptr() != ptr or store.data.data_ptr() != base:
        raise cal.CalibrationUnavailable("unstable probe window or phases")
    evidence.append(phases)
    return store


def _verify(shim, handles, device, seq_len, scratch, forward, reverse, check_stream):
    def case(bm, rows, seq=None, exp=m.STOCK, adversarial=False):
        check_stream()
        fn = handles[m.kernel_symbol(bm, mode=exp.mode)]
        ok, metrics = m.verify_bucket(shim, fn, bm, rows, device, seq_len=seq,
                                      experiment=exp, adversarial=adversarial)
        if ok is not True:
            raise RuntimeError(f"parity failed: BM{bm} M={rows} seq={seq} mode={exp.mode} reverse={exp.reverse}: {metrics}")
        return dict(bm=bm, m=rows, seq_len=seq, adversarial=adversarial, metrics=metrics)

    shared = [case(bm, rows) for bm, rows in ((16, 16), (48, 36), (80, 72), (96, 96))]
    shared.append(case(48, 35, adversarial=True))
    measured_seq = None if seq_len == 8 else seq_len
    results = dict(shared=shared, stock=case(128, 128, measured_seq),
                   route_hw=case(128, 128, measured_seq, _ROUTE_EXP))
    for label, exp, endpoint in (("forward", forward, scratch[0]), ("reverse", reverse, scratch[1])):
        leg = exp._replace(scratch=endpoint)
        results[label] = [case(128, rows, seq, leg) for rows, seq in
                          ((128, None), (128, 4), (128, 2), (128, 1), (97, 6), (96, 6))]
    return results


def _rotations(device, stores):
    original = [m.build_weight_set(device, seed=1000 + i, include_dq=False) for i in range(16)]
    m._validate_pair_weights(original, device)
    placed = []
    for wt, store in zip(original, stores, strict=True):
        packed = m.place_weights(wt, store)
        if (packed.get("_aid_weights") is not store or "_aid_weights" in wt
                or any(packed.get(k) is not wt[k] for k in m.LAUNCH_WEIGHT_KEYS if k not in ("wo_a_w", "wo_a_s"))):
            raise ValueError("placed rotation changed store or non-WoA tensor identity")
        base = store.data.data_ptr()
        m._check_placed_view(packed["wo_a_w"], 16 * m.queue.PAGE, base)
        m._check_placed_view(packed["wo_a_s"], 32768, base + 16 * m.queue.PAGE)
        placed.append(packed)
    return original, placed


def run_placed(shim, handles, device, observer, probe_path, *, seq_len=8, verify_only=False):
    """Use checked handles after verify_cluster_launch; return evidence and optional crossed reports."""
    if not __debug__:
        raise RuntimeError("verification requires assertions enabled")
    if type(seq_len) is not int or seq_len not in m.PAIR_SEQ_LENS or type(verify_only) is not bool:
        raise ValueError("expected sequence length 8, 4, 2 or 1 and boolean verify_only")
    handles = dict(handles)
    names = {m.kernel_symbol(bm) for bm in m.VALID_BMS} | {_AID, _ROUTE}
    if set(handles) != names or len({m._pair_function_address(fn) for fn in handles.values()}) != len(names):
        raise ValueError("expected distinct stock, route_hw and aid_hw handles")
    cal._check_device(m.torch, device)
    stream = m.torch.cuda.current_stream(device)

    def check_stream():
        cal._check_device(m.torch, device)
        if m.torch.cuda.current_stream() != stream:
            raise RuntimeError("current stream changed during diagnostic")

    observations = {}
    result = dict(seq_len=seq_len, observations=observations, calibration_s=0.0, scratch=[], weights=[])

    def checkpoint(label):
        check_stream()
        start = perf_counter()
        report = cal.observe_dynamic(observer, device, samples=4, graph_nodes=16)
        check_stream()
        _check_observation(report)
        observations[label] = report
        result["calibration_s"] += perf_counter() - start

    # Adjacent preparation phases share their boundary observation.
    checkpoint("before_probes")
    start = perf_counter()
    probe = cal.load_probe(probe_path)
    scratch = tuple(_store(device, probe, True, check_stream, result["scratch"]) for _ in range(2))
    stores = tuple(_store(device, probe, False, check_stream, result["weights"])
                   for _ in range(1 if verify_only else 16))
    spans = sorted((s.data.data_ptr(), s.data.nbytes) for s in scratch + stores)
    if any(base + size > following for (base, size), (following, _) in zip(spans, spans[1:])):
        raise cal.CalibrationUnavailable("aliased placement stores")
    result["calibration_s"] += perf_counter() - start
    checkpoint("after_probes")
    forward = m.Experiment("aid_hw", weights=stores, reverse=False)
    reverse = forward._replace(reverse=True)
    result["verification"] = _verify(shim, handles, device, seq_len, scratch, forward, reverse, check_stream)
    if verify_only:
        checkpoint("end")
        return result

    checkpoint("before_rotations")
    original, placed = _rotations(device, stores)  # Parity overwrites store zero.
    checkpoint("after_rotations")
    stock = (handles[m.kernel_symbol(128)], m.STOCK, original)
    route = (handles[_ROUTE], _ROUTE_EXP, original)
    fwd = (handles[_AID], forward, placed)
    rev = (handles[_AID], reverse, placed)
    result["comparisons"] = {}
    for label, a, b in (("stock_aa", stock, stock), ("forward_aa", fwd, fwd),
                        ("forward_vs_reverse", fwd, rev), ("stock_vs_forward", stock, fwd),
                        ("route_vs_forward", route, fwd)):
        check_stream()
        result["comparisons"][label] = m._cross_pair(shim, {"A": a, "B": b}, device, seq_len,
                                                      scratch_stores=scratch, comparison=label)
    checkpoint("end")
    return result
