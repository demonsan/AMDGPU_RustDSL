"""Split BM128 W16 joint_hw diagnostic on two fixed scratch and weight endpoints."""

from time import perf_counter

import g1250_fam_attn_mono as m
import g1250_mono_calibrate as cal
import g1250_mono_dynamic as dy


_PAGE = m.queue.PAGE
_SIZE = m.workspace_layout(128)[0]
_FIRST, _PAGES = 8, 35  # One contiguous [16, 86) MiB probe: arena followed by A/SA.
_ROUTE = m.Experiment("route_hw")
_LOCAL = m.Experiment("joint_hw")
_VARIANTS = {"route": _ROUTE, "local": _LOCAL, "remote": _LOCAL._replace(reverse=True)}
_COMPARISONS = (("route_aa", "route", "route"), ("route_vs_local", "route", "local"),
                ("local_vs_remote", "local", "remote"))


def _scratch(device, probe, check_live):
    check_live()
    raw = m.torch.empty(_SIZE + _PAGE - 1, dtype=m.torch.uint8, device=device)
    ptr = raw.data_ptr()
    if type(ptr) is not int or not 0 < ptr <= (1 << 64) - raw.nbytes or raw.device != device:
        raise cal.CalibrationUnavailable("invalid joint backing allocation")
    start = -ptr % _PAGE
    data = raw[start:start + _SIZE]
    base = m._check_placed_view(data, _SIZE, ptr + start)
    window = data[_FIRST * _PAGE:(_FIRST + _PAGES) * _PAGE]

    def guard():
        check_live()
        if data.device != device or window.device != device:
            raise cal.CalibrationUnavailable("wrong joint probe device")
        m._check_placed_view(data, _SIZE, base)
        m._check_placed_view(window, _PAGES * _PAGE, base + _FIRST * _PAGE)

    def read():
        guard()
        n = len(probe.evidence)
        result = probe(window)
        guard()
        bits = cal.queue.probe_bits(result, _PAGES)
        if len(probe.evidence) != n + 1:
            raise cal.CalibrationUnavailable("missing fresh joint probe evidence")
        entry = probe.evidence[-1]
        if not isinstance(entry, dict) or type(entry.get("label_xor")) is not int or entry["label_xor"] != 1:
            raise cal.CalibrationUnavailable("unverified joint probe label basis")
        fields = (entry.get("weak"), entry.get("agree"), None)
        agree = result[2].tolist() if hasattr(result[2], "tolist") else list(result[2])
        if cal.queue.probe_bits((entry.get("phase"), *fields), _PAGES) != bits or entry["agree"] != agree:
            raise cal.CalibrationUnavailable("inconsistent joint probe evidence")
        if cal.queue.probe_bits((entry.get("raw"), *fields), _PAGES) != (bits ^ ((1 << _PAGES) - 1)):
            raise cal.CalibrationUnavailable("inconsistent joint phase normalization")
        return bits, entry

    bits, first = read()
    repeat, second = read()
    if repeat != bits:
        raise cal.CalibrationUnavailable("unstable joint scratch phases")
    store = m.JointScratch(data, bits & 0xffffffff, (bits >> 32) & 0x7, base)
    m._check_joint_scratch(store, device)
    return store, dict(first_page=_FIRST, arena_bits=store.arena_bits, aux_bits=store.aux_bits, reads=[first, second])


def _verify(shim, handles, device, seq_len, scratch, triples, check_live):
    def case(bm, rows, seq=None, exp=m.STOCK, adversarial=False):
        check_live()
        fn = handles[m.kernel_symbol(bm, mode=exp.mode)]
        ok, metrics = m.verify_bucket(shim, fn, bm, rows, device, seq_len=seq,
                                      experiment=exp, adversarial=adversarial)
        check_live()
        if ok is not True:
            raise RuntimeError(f"parity failed: BM{bm} M={rows} seq={seq} mode={exp.mode} reverse={exp.reverse}: {metrics}")
        return dict(bm=bm, m=rows, seq_len=seq, adversarial=adversarial, metrics=metrics)

    shared = [case(bm, rows) for bm, rows in ((16, 16), (48, 36), (80, 72), (96, 96))]
    shared.append(case(48, 35, adversarial=True))
    measured = None if seq_len == 8 else seq_len  # Match verify_bucket's implicit-length seeds.
    results = dict(shared=shared, stock=case(128, 128, measured), route_hw=case(128, 128, measured, _ROUTE))
    for role, workspace, triple in zip(("local", "remote"), scratch, triples, strict=True):
        exp = _VARIANTS[role]._replace(scratch=workspace, weights=triple)
        results[role] = [case(128, rows, seq, exp) for rows, seq in
                         ((128, None), (128, 4), (128, 2), (128, 1), (97, 6), (96, 6))]
    return results


def _linear_weights(wt, triple, device):
    packed = dict(wt)
    for store, layout in zip(triple, m._JOINT_LAYOUTS, strict=True):
        views = m._weight_destinations(wt, store, layout, linear=True)
        for name, dst in views.items():
            dst.copy_(wt[name])
            if not m.torch.equal(dst, wt[name]):
                raise RuntimeError(f"{name} linear copy failed byte round trip")
        packed.update(views)
        m._check_weight_views(packed, store, layout, linear=True, device=device)
    return packed


def _compare(shim, handles, device, seq_len, scratch, banks, originals, check_live, comparison, a, b):
    names = {"A": a, "B": b}
    roles = {}
    for label, name in names.items():
        exp = _VARIANTS[name]
        roles[label] = (handles[m.kernel_symbol(128, mode=exp.mode)], exp, originals)
    preparation = []

    def prepare_phase(labels):
        # Both old graphs have retired. Scratch and triples stay with X/Y across the swap.
        check_live()
        prepared = {}
        costs = dict(labels=labels)
        for endpoint, label, workspace in zip("XY", labels, scratch, strict=True):
            start = perf_counter()
            fn, exp, sets = roles[label]
            packed = []
            for i, (wt, triple) in enumerate(zip(sets, banks[endpoint], strict=True)):
                if exp.mode == "route_hw":
                    placed = _linear_weights(wt, triple, device)
                elif exp.mode == "joint_hw":
                    placed = m.place_joint_weights(wt, triple, workspace, slot=i, reverse=exp.reverse, qy=False)
                    m.write_joint_record(workspace, i, placed["_joint_rotation"].record)
                else:
                    raise ValueError("expected route_hw or joint_hw")
                if any(placed.get(k) is not src for k, src in wt.items() if k not in m._JOINT_KEYS):
                    raise ValueError("unselected weight changed")
                packed.append(placed)
            if exp.mode == "joint_hw":
                exp = exp._replace(scratch=workspace)
                # Read back the complete table after the last write, before either warmup.
                for i, placed in enumerate(packed):
                    m._verify_joint_record(workspace, i, placed["_joint_rotation"].record)
            m.torch.cuda.synchronize()
            check_live()
            costs[endpoint + "_s"] = perf_counter() - start
            prepared[label] = (fn, exp, packed)
        preparation.append(costs)
        return prepared

    check_live()
    report = m._cross_pair(shim, roles, device, seq_len, n_pairs=16, n_replays=6, comparison=comparison,
                           scratch_stores=scratch, prepare_phase=prepare_phase)
    check_live()
    return dict(report, roles=names, preparation=preparation)


def run_joint_only(shim, handles, device, observer, probe_path, *, verify_only=False, seq_len=8):
    """Run after verify_cluster_launch. Keep all HIP functions and their modules live throughout the run."""
    if not __debug__:
        raise RuntimeError("verification requires assertions enabled")
    if type(seq_len) is not int or seq_len not in m.PAIR_SEQ_LENS or type(verify_only) is not bool:
        raise ValueError("expected sequence length 8, 4, 2 or 1 and boolean verify_only")
    if not verify_only and seq_len != 8:
        raise ValueError("joint timing requires sequence length 8")
    names = {m.kernel_symbol(bm) for bm in m.VALID_BMS} | {m.kernel_symbol(128, mode=e.mode) for e in (_ROUTE, _LOCAL)}
    handles = {name: m._pair_function_address(fn) for name, fn in handles.items()}
    if set(handles) != names or len(set(handles.values())) != 7:
        raise ValueError("expected seven distinct stock, route_hw and joint_hw handles")
    cal._check_device(m.torch, device)
    check_fn = getattr(shim, "mono_check_fn", None)
    if not callable(check_fn):
        raise RuntimeError("joint diagnostics require a shim with mono_check_fn")
    for name in sorted(names):
        if check_fn(handles[name], name.encode("ascii")) != 0:
            raise ValueError(f"HIP function handle does not match {name}")
    stream = m.torch.cuda.current_stream(device)
    result = dict(verify_only=verify_only, seq_len=seq_len, observations={}, scratch={}, weights={})
    workspaces, pinned, storage = [], [], []
    originals, pointers = [], {}

    def register(store):
        storage.append(store.data)
        m._check_joint_disjoint(device, storage)

    def check_live():
        cal._check_device(m.torch, device)
        if m.torch.cuda.current_stream() != stream:
            raise RuntimeError("current stream changed during joint diagnostic")
        for workspace in workspaces:
            m._check_joint_scratch(workspace, device)
        for store, size, base in pinned:
            if store.data.device != device:
                raise cal.CalibrationUnavailable("joint weight store device changed")
            m._check_placed_view(store.data, size, base)
        if pointers and m._pair_pointers(originals) != pointers:
            raise ValueError("original weight storage changed")

    def checkpoint(label):
        check_live()
        report = cal.observe_dynamic(observer, device, samples=4, graph_nodes=16)
        check_live()
        dy._check_observation(report)
        result["observations"][label] = report

    checkpoint("before_probes")
    start = perf_counter()
    probe = cal.load_probe(probe_path)
    for endpoint in "XY":
        workspace, evidence = _scratch(device, probe, check_live)
        register(workspace)
        workspaces.append(workspace)
        result["scratch"][endpoint] = evidence
    scratch = tuple(workspaces)
    banks = {}
    for endpoint in ("X" if verify_only else "XY"):
        bank = []
        readings = result["weights"][endpoint] = []
        for _ in range(1 if verify_only else 16):
            triple, reads = [], {}
            for layout in m._JOINT_LAYOUTS:
                store = dy._store(device, probe, False, check_live, [], weight_pages=layout.pages)
                register(store)
                size = layout.pages * _PAGE
                pinned.append((store, size, m._check_placed_view(store.data, size)))
                triple.append(store)
                reads[layout.projection] = probe.evidence[-2:]
            bank.append(tuple(triple))
            readings.append(reads)
        banks[endpoint] = tuple(bank)
    result["probe_s"] = perf_counter() - start
    checkpoint("after_probes")
    triples = (banks["X"][0], banks["X" if verify_only else "Y"][0])
    result["verification"] = _verify(shim, handles, device, seq_len, scratch, triples, check_live)
    checkpoint("after_verification")

    if not verify_only:
        originals = [m.build_weight_set(device, seed=1000 + i, include_dq=False) for i in range(16)]
        m._validate_pair_weights(originals, device)
        pointers = m._pair_pointers(originals)
        m._check_joint_disjoint(device, storage + [tensor for wt in originals for tensor in wt.values()])
        comparisons = result["comparisons"] = {}
        for label, a, b in _COMPARISONS:
            comparisons[label] = _compare(shim, handles, device, seq_len, scratch, banks, originals,
                                          check_live, label, a, b)
    checkpoint("end")
    if not verify_only:
        exclusions = []
        for label, report in comparisons.items():
            if any(pair[leg]["event_us"] > 130 for pair in report["pairs"] for leg in "AB"):
                exclusions.append(dict(comparison=label, reason="event_us_gt_130"))
            if label == "route_aa" and report["median_abs_crossed_change_pct"] > 1:
                exclusions.append(dict(comparison=label, reason="median_abs_crossed_change_pct_gt_1"))
        result.update(qualified=not exclusions, exclusions=exclusions)
    return result
