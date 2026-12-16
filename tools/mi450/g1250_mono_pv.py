"""Split BM128 W16 upper-PV diagnostic. Original weights and linear grouped A/SA."""

from time import perf_counter

import g1250_fam_attn_mono as m
import g1250_mono_calibrate as cal
import g1250_mono_dynamic as dy


_PAGE = m.queue.PAGE
_SIZE = m.workspace_layout(128)[0]
_WINDOWS = (16, 32)  # First absolute 2 MiB page of each surviving 16 MiB window.
_ROUTE = m.Experiment("route_hw")
_LOCAL = m.Experiment("pv_hi_hw")
_VARIANTS = {"route": _ROUTE, "local": _LOCAL, "remote": _LOCAL._replace(reverse=True),
             "identity": _LOCAL._replace(pv_identity=True)}
_COMPARISONS = (("route_aa", "route", "route"), ("route_vs_identity", "route", "identity"),
                ("route_vs_local", "route", "local"), ("identity_vs_local", "identity", "local"),
                ("local_vs_remote", "local", "remote"))


def _store(device, probe, check_stream, previous):
    check_stream()
    raw = m.torch.empty(_SIZE + _PAGE - 1, dtype=m.torch.uint8, device=device)
    ptr = raw.data_ptr()
    if type(ptr) is not int or not 0 < ptr <= (1 << 64) - raw.nbytes or raw.device != device:
        raise cal.CalibrationUnavailable("invalid PV backing allocation")
    start = -ptr % _PAGE
    data = raw[start:start + _SIZE]
    base = m._check_placed_view(data, _SIZE, ptr + start)
    if any(abs(base - other.base) < _SIZE for other in previous):
        raise cal.CalibrationUnavailable("overlapping PV workspaces")

    def guard(window, page):
        check_stream()
        if data.device != device or window.device != device:
            raise cal.CalibrationUnavailable("wrong PV probe device")
        m._check_placed_view(data, _SIZE, base)
        m._check_placed_view(window, 8 * _PAGE, base + page * _PAGE)

    def read(window, page):
        guard(window, page)
        n = len(probe.evidence)
        result = probe(window)
        guard(window, page)
        bits = cal.queue.probe_bits(result, 8)
        if len(probe.evidence) != n + 1:
            raise cal.CalibrationUnavailable("missing fresh PV probe evidence")
        entry = probe.evidence[-1]
        if not isinstance(entry, dict) or type(entry.get("label_xor")) is not int or entry["label_xor"] != 1:
            raise cal.CalibrationUnavailable("unverified PV probe label basis")
        evidence = (entry.get("phase"), entry.get("weak"), entry.get("agree"), None)
        agree = result[2].tolist() if hasattr(result[2], "tolist") else list(result[2])
        if cal.queue.probe_bits(evidence, 8) != bits or entry["agree"] != agree:
            raise cal.CalibrationUnavailable("inconsistent PV probe evidence")
        if "raw" not in entry or cal.queue.probe_bits((entry["raw"], *evidence[1:]), 8) != (bits ^ 0xff):
            raise cal.CalibrationUnavailable("inconsistent PV phase normalization")
        return bits, entry

    bits, windows = 0, []
    for i, page in enumerate(_WINDOWS):
        window = data[page * _PAGE:(page + 8) * _PAGE]
        first, a = read(window, page)
        repeat, b = read(window, page)
        if first != repeat:
            raise cal.CalibrationUnavailable("unstable PV window phases")
        bits |= first << (8 * i)
        windows.append(dict(first_page=page, reads=[a, b]))
    return m.PvStore(data, bits, base), dict(bits=bits, windows=windows)


def _pv_slots(bits):
    """Absolute scratch slots in logical (d, u) order, independent of kernel split/row arithmetic."""
    if type(bits) is not int or not 0 <= bits <= 0xffff:
        raise ValueError("expected 16 PV phases without the identity flag")
    slots = []
    for d in range(2):
        for u in range(1024):
            pair = 1024 + 1024 * (u >> 9) + (u & 511)
            side = (d ^ (bits >> (u >> 6)) ^ (pair >> 2) ^ (pair >> 5)) & 1
            slots.append(2 * pair + side)
    return slots


def _snapshot(act, exp):
    # M=128 only: all slots here are live S3 bytes, untouched by the S4/S5 aliases below them.
    data = act["scratch"]
    if act["m_rows"] != 128 or (exp.scratch is not None and data is not exp.scratch.data):
        raise ValueError("expected the full PV witness on the launch workspace")
    if exp.mode == "route_hw" or exp.pv_identity:
        upper = m.torch.cat([data[p * _PAGE:(p + 8) * _PAGE] for p in _WINDOWS])
        upper = upper.view(-1, m.queue.GRANULE)
    else:
        phases = exp.scratch.bits ^ (0xffff if exp.reverse else 0)
        index = m.torch.tensor(_pv_slots(phases), dtype=m.torch.long, device=data.device)
        upper = data.view(-1, m.queue.GRANULE).index_select(0, index)
    if upper.nbytes != (32 << 20):
        raise RuntimeError("incomplete upper PV witness")
    # Save bytes before verify_bucket overwrites these same buffers on changed-SWA replay.
    outputs = {k: act[k].view(m.torch.uint8).clone() for k in ("h_out", "x_ffn", "gates_out", "win_kv")}
    return dict(upper_pv=upper, **outputs)


def _verify(shim, handles, device, seq_len, scratch, check_stream):
    measured = None if seq_len == 8 else seq_len  # Match verify_bucket's implicit-length seeds.
    reference, equality = {}, {}

    def case(bm, rows, seq=None, exp=m.STOCK, adversarial=False, witness=None):
        snapshots = []

        def observe(act):
            check_stream()
            snapshots.append(_snapshot(act, exp))

        check_stream()
        fn = handles[m.kernel_symbol(bm, mode=exp.mode)]
        options = {} if witness is None else {"observe_act": observe}
        ok, metrics = m.verify_bucket(shim, fn, bm, rows, device, seq_len=seq, experiment=exp,
                                      adversarial=adversarial, **options)
        check_stream()
        if ok is not True:
            raise RuntimeError(f"parity failed: BM{bm} M={rows} seq={seq} mode={exp.mode}: {metrics}")
        if witness is not None:
            if len(snapshots) != 1:
                raise RuntimeError(f"missing or ambiguous {witness} PV witness")
            if witness == "route":
                reference.update(snapshots[0])
            else:
                checks = {k: m.torch.equal(ref, snapshots[0][k]) for k, ref in reference.items()}
                if not checks or any(v is not True for v in checks.values()):
                    raise RuntimeError(f"{witness} bitwise mismatch against route_hw: {checks}")
                equality[witness] = checks
        return dict(bm=bm, m=rows, seq_len=seq, adversarial=adversarial, metrics=metrics)

    shared = [case(bm, rows) for bm, rows in ((16, 16), (48, 36), (80, 72), (96, 96))]
    shared.append(case(48, 35, adversarial=True))
    results = dict(shared=shared, stock=case(128, 128, measured),
                   route_hw=case(128, 128, measured, _ROUTE, witness="route"))
    for label, endpoint in (("local", scratch[0]), ("remote", scratch[1]), ("identity", scratch[0])):
        exp = _VARIANTS[label]._replace(scratch=endpoint)
        results[label] = [case(128, rows, seq, exp, witness=label if rows == 128 and seq == measured else None)
                          for rows, seq in ((128, None), (128, 4), (128, 2), (128, 1), (97, 6), (96, 6))]
    results["bitwise"] = dict(m=128, seq_len=seq_len, upper_pv_bytes=32 << 20, equal_to_route_hw=equality)
    return results


def run_pv_only(shim, handles, device, observer, probe_path, *, verify_only=False, seq_len=8):
    """Use seven checked handles after verify_cluster_launch. Never reuse another call's phases.

    Timed reports retain all comparisons. Only qualified=True admits the process;
    exclusions lists each failed timing gate by comparison and reason.
    """
    if not __debug__:
        raise RuntimeError("verification requires assertions enabled")
    if type(seq_len) is not int or seq_len not in m.PAIR_SEQ_LENS or type(verify_only) is not bool:
        raise ValueError("expected sequence length 8, 4, 2 or 1 and boolean verify_only")
    if not verify_only and seq_len != 8:
        raise ValueError("the upper PV timing plan requires sequence length 8")
    handles = dict(handles)
    names = {m.kernel_symbol(bm) for bm in m.VALID_BMS} | {m.kernel_symbol(128, mode=e.mode) for e in (_ROUTE, _LOCAL)}
    if set(handles) != names or len({m._pair_function_address(fn) for fn in handles.values()}) != len(names):
        raise ValueError("expected distinct stock, route_hw and pv_hi_hw handles")
    cal._check_device(m.torch, device)
    stream = m.torch.cuda.current_stream(device)
    result = dict(verify_only=verify_only, seq_len=seq_len, observations={}, scratch={})
    stores = []
    originals, pointers = [], {}

    def check_stream():
        cal._check_device(m.torch, device)
        if m.torch.cuda.current_stream() != stream:
            raise RuntimeError("current stream changed during PV diagnostic")
        for store in stores:
            m._check_pv_store(store, device)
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
    for endpoint in "XY":
        store, evidence = _store(device, probe, check_stream, stores)
        stores.append(store)
        result["scratch"][endpoint] = evidence
    scratch = tuple(stores)
    result["calibration_s"] = perf_counter() - start
    checkpoint("after_probes")
    result["verification"] = _verify(shim, handles, device, seq_len, scratch, check_stream)
    if not verify_only:
        checkpoint("before_rotations")
        originals = [m.build_weight_set(device, seed=1000 + i, include_dq=False) for i in range(16)]
        m._validate_pair_weights(originals, device)
        pointers = m._pair_pointers(originals)
        for store in scratch:
            for wt in originals:
                m._check_pv_disjoint(store, wt)
        checkpoint("after_rotations")
        legs = {name: (handles[m.kernel_symbol(128, mode=exp.mode)], exp, originals) for name, exp in _VARIANTS.items()}
        result["comparisons"] = {}
        for label, a, b in _COMPARISONS:
            check_stream()
            report = m._cross_pair(shim, {"A": legs[a], "B": legs[b]}, device, seq_len, n_pairs=16, n_replays=6,
                                   scratch_stores=scratch, comparison=label)
            check_stream()
            result["comparisons"][label] = dict(report, roles=dict(A=a, B=b))
    checkpoint("end")
    if not verify_only:
        # Admission applies to the entire timed process. Keep every sample even on exclusion.
        exclusions = []
        for label, report in result["comparisons"].items():
            if any(p[leg]["event_us"] > 130 for p in report["pairs"] for leg in "AB"):
                exclusions.append(dict(comparison=label, reason="event_us_gt_130"))
            if label == "route_aa" and not report["median_abs_crossed_change_pct"] <= 1:
                exclusions.append(dict(comparison=label, reason="median_abs_crossed_change_pct_gt_1"))
        result.update(qualified=not exclusions, exclusions=exclusions)
    return result
