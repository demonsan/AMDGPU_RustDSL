"""Split BM128 single-projection experiments. Both activation endpoints keep linear scratch."""

from time import perf_counter

import g1250_fam_attn_mono as m
import g1250_mono_calibrate as cal
import g1250_mono_dynamic as dy


_PAGE = m.queue.PAGE
_WOA = m.queue.WEIGHT_MODES["woa_w_hw"].views()
_ROUTE = m.Experiment("route_hw")
_LOCAL = m.Experiment("woa_w_hw", reverse=False)
_REMOTE = m.Experiment("woa_w_hw", reverse=True)


def _variants(projection):
    mode = m.queue.weight_mode(projection)
    return {"route": _ROUTE, "local": _LOCAL._replace(mode=mode), "remote": _REMOTE._replace(mode=mode)}


def _verify(shim, handles, device, seq_len, store, check_stream, *, projection="woa"):
    def case(bm, rows, seq=None, exp=m.STOCK, adversarial=False):
        check_stream()
        fn = handles[m.kernel_symbol(bm, mode=exp.mode)]
        ok, metrics = m.verify_bucket(shim, fn, bm, rows, device, seq_len=seq,
                                      experiment=exp, adversarial=adversarial)
        if ok is not True:
            raise RuntimeError(f"parity failed: BM{bm} M={rows} seq={seq} mode={exp.mode} reverse={exp.reverse}")
        return dict(bm=bm, m=rows, seq_len=seq, adversarial=adversarial, metrics=metrics)

    shared = [case(bm, rows) for bm, rows in ((16, 16), (48, 36), (80, 72), (96, 96))]
    shared.append(case(48, 35, adversarial=True))
    measured = None if seq_len == 8 else seq_len
    results = dict(shared=shared, stock=case(128, 128, measured), route_hw=case(128, 128, measured, _ROUTE))
    # verify_bucket scatters from its fresh golden weights on every call, including the direction change.
    variants = _variants(projection)
    for label in ("local", "remote"):
        leg = variants[label]._replace(weights=(store,))
        results[label] = [case(128, rows, seq, leg) for rows, seq in
                          ((128, None), (128, 4), (128, 2), (128, 1), (97, 6), (96, 6))]
    return results


def _pack(wt, store, exp, device, *, projection="woa"):
    mode = m.queue.weight_mode(projection)
    layout = m.queue.WEIGHT_MODES[mode]
    linear = exp.mode == "route_hw"
    if store.data.device != device or exp.key is not None or exp.scratch is not None:
        raise ValueError("expected weight bank on the selected device and linear scratch")
    if linear:
        if exp.weights or exp.reverse is not False:
            raise ValueError("route requires unmarked linear weights")
        views = m._weight_destinations(wt, store, layout, linear=True)
        for name, dst in views.items():
            dst.copy_(wt[name])
            if not m.torch.equal(dst, wt[name]):
                raise RuntimeError(f"{name} linear copy failed byte round trip")
        packed = {**wt, **views}
        m._check_weight_views(packed, store, layout, linear=True, device=device)
    else:
        if exp.mode != mode or (exp.weights and not any(store is s for s in exp.weights)):
            raise ValueError("wrong projection or weight bank")
        # place_weights checks the inverse gather byte-for-byte before returning.
        control = m.queue.launch_word(mode, weight_bits=store.bits, reverse=exp.reverse)
        options = {} if projection == "woa" else {"projection": projection}
        packed = m.place_weights(wt, store, weight_only_reverse=exp.reverse, **options)
        m._check_weight_binding(packed, store, layout, control, device)
    if any(packed.get(k) is not src for k, src in wt.items() if k not in (layout.w, layout.sw)):
        raise ValueError("unselected weight changed")
    return packed


def _compare(shim, handles, device, seq_len, banks, originals, check_live, comparison, a, b, *, projection="woa"):
    names = {"A": a, "B": b}
    variants = _variants(projection)
    options = {} if projection == "woa" else {"projection": projection}
    roles = {}
    for label, name in names.items():
        exp = variants[name]
        roles[label] = (handles[m.kernel_symbol(128, mode=exp.mode)], exp, originals)
    preparation = []

    def prepare_phase(labels):
        # _cross_pair has retired both graphs. Banks follow endpoints, not A/B roles.
        check_live()
        prepared = {}
        costs = dict(labels=labels)
        for endpoint, label in zip("XY", labels, strict=True):
            start = perf_counter()
            bank = banks[endpoint]
            fn, exp, sets = roles[label]
            if exp.mode in m.queue.WEIGHT_MODES:
                exp = exp._replace(weights=bank)
            packed = [_pack(wt, store, exp, device, **options) for wt, store in zip(sets, bank, strict=True)]
            m.torch.cuda.synchronize()
            check_live()
            costs[endpoint + "_s"] = perf_counter() - start
            prepared[label] = (fn, exp, packed)
        preparation.append(costs)
        return prepared

    check_live()
    report = m._cross_pair(shim, roles, device, seq_len, n_pairs=16, n_replays=6,
                           comparison=comparison, prepare_phase=prepare_phase)
    check_live()
    return dict(report, roles=names, preparation=preparation)


def run_weight_only(shim, handles, device, observer, probe_path, *, projection="woa", verify_only=False, seq_len=8):
    """Caller has verified the no-TDM cluster probe and exact symbols on this device."""
    if not __debug__:
        raise RuntimeError("verification requires assertions enabled")
    if type(seq_len) is not int or seq_len not in m.PAIR_SEQ_LENS or type(verify_only) is not bool:
        raise ValueError("expected sequence length 8, 4, 2 or 1 and boolean verify_only")
    mode = m.queue.weight_mode(projection)
    pages = m.queue.WEIGHT_MODES[mode].pages
    size = pages * _PAGE
    probe_options = {} if pages == 17 else {"weight_pages": pages}
    options = {} if projection == "woa" else {"projection": projection}
    handles = dict(handles)
    names = {m.kernel_symbol(bm) for bm in m.VALID_BMS} | {m.kernel_symbol(128, mode=k) for k in (_ROUTE.mode, mode)}
    if set(handles) != names or len({m._pair_function_address(fn) for fn in handles.values()}) != len(names):
        raise ValueError(f"expected distinct stock, route_hw and {mode} handles")
    cal._check_device(m.torch, device)
    stream = m.torch.cuda.current_stream(device)
    pinned = []
    originals, pointers = [], {}
    result = dict(projection=projection, seq_len=seq_len, observations={}, weights={})

    def check_stream():
        cal._check_device(m.torch, device)
        if m.torch.cuda.current_stream() != stream:
            raise RuntimeError("current stream changed during diagnostic")
        for store, base in pinned:
            if store.data.device != device:
                raise cal.CalibrationUnavailable("weight store device changed")
            m._check_placed_view(store.data, size, base)
        if originals and m._pair_pointers(originals) != pointers:
            raise ValueError("original weight storage changed")

    def checkpoint(label):
        check_stream()
        report = cal.observe_dynamic(observer, device, samples=4, graph_nodes=16)
        check_stream()
        dy._check_observation(report)
        result["observations"][label] = report

    checkpoint("before_probes")
    start = perf_counter()
    probe = cal.load_probe(probe_path)
    banks = {}
    for endpoint in ("X" if verify_only else "XY"):
        bank, evidence = [], []
        reads = result["weights"][endpoint] = []
        for _ in range(1 if verify_only else 16):
            store = dy._store(device, probe, False, check_stream, evidence, **probe_options)
            base = m._check_placed_view(store.data, size)
            if any(abs(base - other) < size for _, other in pinned):
                raise cal.CalibrationUnavailable("overlapping weight stores")
            pinned.append((store, base))
            bank.append(store)
            reads.append(probe.evidence[-2:])  # Both checked readings, including raw phases and polarity.
        banks[endpoint] = tuple(bank)
    result["probe_s"] = perf_counter() - start
    checkpoint("after_probes")
    result["verification"] = _verify(shim, handles, device, seq_len, banks["X"][0], check_stream, **options)
    checkpoint("after_verification")

    if not verify_only:
        originals = [m.build_weight_set(device, seed=1000 + i, include_dq=False) for i in range(16)]
        m._validate_pair_weights(originals, device)
        pointers = m._pair_pointers(originals)
        # Neither linear copies nor scatters may overwrite a source for a later half.
        for (i, key), ptr in pointers.items():
            end = ptr + originals[i][key].nbytes
            if any(ptr < base + size and base < end for _, base in pinned):
                raise ValueError("weight store overlaps original weights")

        result["comparisons"] = {}
        for label, a, b in (("route_aa", "route", "route"), ("route_vs_local", "route", "local"),
                            ("local_vs_remote", "local", "remote")):
            result["comparisons"][label] = _compare(shim, handles, device, seq_len, banks, originals,
                                                     check_stream, label, a, b, **options)
    checkpoint("end")
    return result
