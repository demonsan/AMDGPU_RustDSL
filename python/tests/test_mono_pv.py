"""Host-only upper-PV probing, bitwise witnesses and split BM128 crossover."""

import ctypes
import json
import struct
import sys
import unittest
from unittest import mock

if __package__:
    from . import test_mono_weight as fx
else:
    import test_mono_weight as fx


# Share the torch-free launcher, byte views and observation fixture, including their type identities.
m, cal = fx.m, fx.cal
Buffer, DEVICE, PAGE, ROUTE = fx.Buffer, fx.DEVICE, fx.PAGE, fx.ROUTE
with mock.patch.dict(sys.modules, g1250_fam_attn_mono=m, g1250_mono_calibrate=cal, g1250_mono_dynamic=fx.dy):
    pv = fx.load("g1250_mono_pv")
PV = m.kernel_symbol(128, mode="pv_hi_hw")
OUTPUTS = ("h_out", "x_ffn", "gates_out", "win_kv")
CASES = {"route_aa": ("route", "route"), "route_vs_identity": ("route", "identity"),
         "route_vs_local": ("route", "local"), "identity_vs_local": ("identity", "local"),
         "local_vs_remote": ("local", "remote")}


class WitnessTests(unittest.TestCase):
    def test_slot_pairs_and_byte_boundary_inverse(self):
        for bad in (None, True, False, -1, 65536, 1.0):
            with self.assertRaises(ValueError):
                pv._pv_slots(bad)
        granule = 16384
        pages = [*range(16, 24), *range(32, 40)]
        physical = [page * 128 + slot for page in pages for slot in range(128)]
        logical = [page * PAGE + i * granule for page in pages for i in range(128)]
        for bits in (0, 0xffff, 0xa53c, *(1 << i for i in range(16))):
            slots = pv._pv_slots(bits)
            self.assertEqual(sorted(slots), physical)
            self.assertEqual(slots[1024:], [s ^ 1 for s in slots[:1024]])
            self.assertEqual(pv._pv_slots(bits ^ 0xffff), [s ^ 1 for s in slots])
            # Decode physical page/side independently; tag both ends of every 16 KiB row.
            tags = {}
            for slot in physical:
                page, within = divmod(slot, 128)
                phase = pages.index(page)
                pair, side = divmod(within, 2)
                domain = side ^ ((bits >> phase) & 1) ^ ((pair >> 2) & 1) ^ (pair >> 5)
                offset = (domain + 1) * (32 << 20) + (phase * 64 + pair) * granule
                tags[slot] = (offset, offset + granule - 1)
            self.assertEqual([tags[s] for s in slots], [(x, x + granule - 1) for x in logical])

    def test_snapshot_linear_or_gather_and_cloned_outputs(self):
        data = mock.MagicMock(device=DEVICE)
        windows = [mock.sentinel.first, mock.sentinel.second]
        store = m.PvStore(data, 0x2184, PAGE)
        act = dict(m_rows=128, scratch=data, **{k: mock.Mock() for k in OUTPUTS})
        local = m.Experiment("pv_hi_hw", scratch=store)
        for exp, bits in ((m.Experiment("route_hw"), None), (local._replace(pv_identity=True), None),
                          (local, 0x2184), (local._replace(reverse=True), 0xde7b)):
            data.reset_mock()
            data.__getitem__.side_effect = windows * 2  # Full and deliberately short snapshots.
            for key in OUTPUTS:
                act[key].reset_mock()
            with mock.patch.object(m, "torch") as torch:
                upper = (torch.cat.return_value.view.return_value if bits is None else
                         data.view.return_value.index_select.return_value)
                upper.nbytes = 32 << 20
                saved = pv._snapshot(act, exp)
                self.assertEqual(set(saved), {"upper_pv", *OUTPUTS})
                self.assertIs(saved["upper_pv"], upper)
                for key in OUTPUTS:
                    act[key].view.assert_called_once_with(torch.uint8)
                    act[key].view.return_value.clone.assert_called_once_with()
                    self.assertIs(saved[key], act[key].view.return_value.clone.return_value)
                if bits is None:
                    self.assertEqual(data.__getitem__.call_args_list, [mock.call(slice(32 << 20, 48 << 20)),
                                                                     mock.call(slice(64 << 20, 80 << 20))])
                    torch.cat.assert_called_once_with(windows)
                    torch.cat.return_value.view.assert_called_once_with(-1, 16384)
                    torch.tensor.assert_not_called()
                else:
                    torch.tensor.assert_called_once_with(pv._pv_slots(bits), dtype=torch.long, device=DEVICE)
                    data.view.assert_called_once_with(-1, 16384)
                    data.view.return_value.index_select.assert_called_once_with(0, torch.tensor.return_value)
                    torch.cat.assert_not_called()
                upper.nbytes -= 1
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    pv._snapshot(act, exp)
        for changes in (dict(m_rows=97), dict(m_rows=96), dict(scratch=object())):
            with self.assertRaises(ValueError):
                pv._snapshot({**act, **changes}, local)

    def test_real_verifier_observes_repeat_before_changed_swa_graph(self):
        store = m.PvStore(Buffer(PAGE, 90 << 20), 1, PAGE)
        exp = m.Experiment("pv_hi_hw", scratch=store)
        inputs = ("h_in", "sub_prev", "win_kv_init", "swa_slots", "kv_idx_p", "kv_idx_w")
        act = {k: mock.MagicMock() for k in (*OUTPUTS, *inputs)}
        act["swa_slots"].__ge__.return_value = mock.Mock()
        shim, trace = mock.Mock(), []
        shim.mono_launch_cluster.return_value = 0
        act["h_in"].mul_.side_effect = lambda factor: trace.append("change")
        torch = mock.MagicMock(uint8=store.data.dtype)
        torch.isnan.return_value.any.return_value = torch.isinf.return_value.any.return_value = False
        torch.equal.side_effect = [True] * 5 + [False]  # Four repeats, untouched SWA, changed payload.
        torch.cuda.CUDAGraph.return_value.replay.side_effect = lambda: trace.append("replay")
        with mock.patch.object(m, "torch", torch), mock.patch.object(m, "build_weight_set", return_value={}), \
                mock.patch.object(m, "build_activation_set", return_value=act), \
                mock.patch.object(m, "pack_mono_kernarg", return_value=bytes(288)), \
                mock.patch.object(m, "attn_mono_pytorch_golden", return_value=act), \
                mock.patch.object(m, "check_sync", side_effect=lambda a, n: trace.append(n)), \
                mock.patch.object(m, "mla_error", side_effect=[(None, .01), (None, .02)]), \
                mock.patch.object(m, "cosine_sim", return_value=1.):
            ok, metrics = m.verify_bucket(shim, 1, 128, 128, DEVICE, experiment=exp, observe_act=trace.append)
        self.assertIs(ok, True)
        self.assertEqual(trace, [1, 2, act, "change", "replay", 3])
        act["kv_idx_w"].__setitem__.assert_called_once_with((0, -1), 0)
        self.assertEqual(shim.mono_launch_cluster.call_count, 3)
        self.assertEqual(metrics["mla"], dict(worst_token_rel_l2=.01, changed_swa_rel_l2=.02))


class PvTests(unittest.TestCase):
    def setUp(self):
        def patch(obj, name, **kwargs):
            p = mock.patch.object(obj, name, **kwargs)
            self.addCleanup(p.stop)
            return p.start()

        self.handles = {m.kernel_symbol(bm): bm for bm in (16, 48, 80, 96, 128)}
        self.handles.update({ROUTE: 129, PV: 130})
        patch(m.torch, "Tensor", new=Buffer)
        self.cuda = patch(m.torch, "cuda")
        self.cuda.current_device.return_value = 0
        self.cuda.is_current_stream_capturing.return_value = False
        self.cuda.current_stream.return_value = object()
        self.empty = patch(m.torch, "empty", side_effect=lambda size, **kw:
                           Buffer(64 * self.empty.call_count * PAGE + 7, size))
        self.probe = mock.Mock(evidence=[], side_effect=self.read)
        self.loader = patch(cal, "load_probe", return_value=self.probe)
        self.observe = patch(cal, "observe_dynamic", side_effect=lambda *a, **kw: fx.observation())
        self.verify = patch(m, "verify_bucket", side_effect=self.verify_case)
        self.snapshot = patch(pv, "_snapshot", side_effect=lambda act, exp: {k: (exp, k) for k in ("upper_pv", *OUTPUTS)})
        self.equal = patch(m.torch, "equal", return_value=True)
        self.build = patch(m, "build_weight_set", side_effect=lambda *a, **kw: fx.original_weights())
        self.place = patch(m, "place_weights", side_effect=AssertionError("PV must not scatter weights"))

    def read(self, window):
        # A distinct byte per window, including on subsequent calls to run_pv_only.
        byte = 0x81 + (self.probe.call_count - 1) // 2
        phase = [(byte >> i) & 1 for i in range(8)]
        self.probe.evidence.append(dict(raw=[1 - b for b in phase], phase=phase.copy(), label_xor=1,
                                        weak=0, agree=[.9] * 8, rotations=4))
        return phase, 0, [.9] * 8, 4

    def verify_case(self, shim, fn, bm, rows, device, *, experiment, observe_act=None, **kwargs):
        if observe_act is not None:
            observe_act(dict(m_rows=rows, scratch=experiment.scratch.data if experiment.scratch else None))
        return True, {"mla": {"changed_swa_rel_l2": .01}}

    def invoke(self, **options):
        return pv.run_pv_only("shim", self.handles, DEVICE, "observer", "probe", **options)

    def test_preconditions_before_observation(self):
        for name in tuple(self.handles):
            with mock.patch.dict(self.handles), self.assertRaises(ValueError):
                del self.handles[name]
                self.invoke()
        for extra in ({PV: ctypes.c_void_p(129)}, {PV: ctypes.c_void_p()}, {PV + "_reverse": 131}):
            with mock.patch.dict(self.handles, extra), self.assertRaises(ValueError):
                self.invoke()
        for options in (dict(seq_len=True), dict(seq_len=4), dict(verify_only=1), dict(seq_len=6, verify_only=True)):
            with self.assertRaises(ValueError):
                self.invoke(**options)
        with mock.patch.object(self.cuda, "current_device", return_value=1), self.assertRaises(ValueError):
            self.invoke()
        with mock.patch.object(self.cuda, "is_current_stream_capturing", return_value=True), self.assertRaises(RuntimeError):
            self.invoke()
        with mock.patch.object(self.cuda, "current_stream", side_effect=[1, 2]), self.assertRaisesRegex(RuntimeError, "stream"):
            self.invoke()
        self.observe.assert_not_called()
        self.loader.assert_not_called()

    def test_double_read_live_windows_and_no_cached_phases(self):
        for run, seq in enumerate((8, 2)):
            self.verify.reset_mock()
            self.snapshot.reset_mock()
            self.equal.reset_mock()
            result = self.invoke(verify_only=True, seq_len=seq)
            json.dumps(result, allow_nan=False)
            self.assertEqual(set(result), {"verify_only", "seq_len", "observations", "scratch", "calibration_s", "verification"})
            self.assertEqual(list(result["observations"]), ["before_probes", "after_probes", "end"])
            self.assertGreaterEqual(result["calibration_s"], 0)
            self.assertEqual(list(result["scratch"]), ["X", "Y"])
            stores = self.check_verification(result["verification"], seq)
            for i, store in enumerate(stores):
                endpoint = 2 * run + i
                base = (64 * (endpoint + 1) + 1) * PAGE
                self.assertIsInstance(store, m.PvStore)
                self.assertEqual((store.base, store.data.ptr, store.data.nbytes), (base, base, 90 << 20))
                self.assertEqual(store.bits, 0x8281 + 0x0202 * endpoint)
                windows = []
                for j, page in enumerate((16, 32)):
                    n = 4 * endpoint + 2 * j
                    first, repeat = [c.args[0] for c in self.probe.call_args_list[n:n + 2]]
                    self.assertIs(first, repeat)
                    self.assertEqual((first.ptr, first.nbytes), (base + page * PAGE, 8 * PAGE))
                    windows.append(dict(first_page=page, reads=self.probe.evidence[n:n + 2]))
                self.assertEqual(result["scratch"]["XY"[i]], dict(bits=store.bits, windows=windows))
        self.assertEqual(self.loader.call_args_list, [mock.call("probe")] * 2)
        self.assertEqual(self.empty.call_args_list, [mock.call((90 << 20) + PAGE - 1, dtype=m.torch.uint8, device=DEVICE)] * 4)
        self.assertEqual(self.probe.call_count, 16)
        self.assertEqual(self.observe.call_args_list, [mock.call("observer", DEVICE, samples=4, graph_nodes=16)] * 6)
        self.build.assert_not_called()

    def check_verification(self, verification, seq):
        measured = None if seq == 8 else seq
        calls = self.verify.call_args_list
        self.assertEqual(len(calls), 25)
        self.assertEqual([c.args[1:4] for c in calls[:7]], [(16, 16, 16), (48, 48, 36), (80, 80, 72),
                         (96, 96, 96), (48, 48, 35), (128, 128, 128), (129, 128, 128)])
        self.assertEqual([c.kwargs["adversarial"] for c in calls], [False] * 4 + [True] + [False] * 20)
        self.assertEqual([c.kwargs["seq_len"] for c in calls[:7]], [None] * 5 + [measured] * 2)
        self.assertEqual([c.kwargs["experiment"] for c in calls[:7]], [m.STOCK] * 6 + [m.Experiment("route_hw")])
        stores = tuple(calls[i].kwargs["experiment"].scratch for i in (7, 13))
        for i, role in enumerate(("local", "remote", "identity")):
            batch = calls[7 + i * 6:13 + i * 6]
            self.assertEqual([(c.args[3], c.kwargs["seq_len"]) for c in batch],
                             [(128, None), (128, 4), (128, 2), (128, 1), (97, 6), (96, 6)])
            for call, row in zip(batch, verification[role], strict=True):
                self.assertEqual(call.args[1:3], (130, 128))
                exp = call.kwargs["experiment"]
                self.assertIs(exp.scratch, stores[i % 2])
                self.assertEqual(exp, m.Experiment("pv_hi_hw", scratch=stores[i % 2], reverse=i == 1, pv_identity=i == 2))
                self.assertEqual(row["metrics"]["mla"]["changed_swa_rel_l2"], .01)
        witnessed = [c for c in calls if "observe_act" in c.kwargs]
        self.assertEqual([(c.args[1], c.args[3], c.kwargs["seq_len"]) for c in witnessed],
                         [(129, 128, measured)] + [(130, 128, measured)] * 3)
        experiments = [c.kwargs["experiment"] for c in witnessed]
        self.assertEqual([c.args[1] for c in self.snapshot.call_args_list], experiments)
        checks = dict.fromkeys(("upper_pv", *OUTPUTS), True)
        self.assertEqual(self.equal.call_args_list, [mock.call((experiments[0], k), (exp, k))
                                                     for exp in experiments[1:] for k in checks])
        self.assertEqual(verification["bitwise"], dict(m=128, seq_len=seq, upper_pv_bytes=32 << 20,
                         equal_to_route_hw=dict.fromkeys(("local", "remote", "identity"), checks)))
        return stores

    def test_bad_last_read_stops_before_verification(self):
        for fault in ("stale", "missing_raw", "raw", "basis", "phase", "repeat", "weak", "agree", "moved", "device"):
            def corrupt(window):
                result = self.read(window)
                if self.probe.call_count != 8:
                    return result
                entry = self.probe.evidence[-1]
                if fault == "stale":
                    self.probe.evidence.pop()
                elif fault == "missing_raw":
                    del entry["raw"]
                elif fault == "raw":
                    entry["raw"][0] ^= 1
                elif fault == "basis":
                    entry["label_xor"] = True
                elif fault == "phase":
                    entry["phase"][0] ^= 1
                elif fault == "repeat":
                    result[0][0] ^= 1
                    entry["phase"][0] ^= 1
                    entry["raw"][0] ^= 1
                elif fault == "weak":
                    entry["weak"] = 1
                elif fault == "agree":
                    result[2][-1] = .89
                elif fault == "moved":
                    window.ptr += PAGE
                elif fault == "device":
                    window.device = fx.Device("cuda", 1)
                return result

            self.probe.reset_mock()
            self.probe.side_effect = corrupt
            error = ValueError if fault == "moved" else cal.CalibrationUnavailable
            with self.subTest(fault=fault), self.assertRaises(error):
                self.invoke()
            self.assertEqual(self.probe.call_count, 8)
            self.verify.assert_not_called()

    def test_overlap_or_moved_workspace(self):
        with mock.patch.object(m.torch, "empty", side_effect=[Buffer(PAGE, 46 * PAGE), Buffer(45 * PAGE, 46 * PAGE)]), \
                self.assertRaisesRegex(cal.CalibrationUnavailable, "overlapping"):
            self.invoke()
        self.verify.assert_not_called()

        def move(*args, **kwargs):
            result = self.verify_case(*args, **kwargs)
            if self.verify.call_count == 8:
                kwargs["experiment"].scratch.data.ptr += PAGE
            return result

        self.verify.side_effect = move
        with self.assertRaisesRegex(ValueError, "calibrated byte view"):
            self.invoke()
        self.assertEqual(self.verify.call_count, 8)
        self.build.assert_not_called()

    def test_bitwise_and_parity_fail_closed(self):
        for key in ("upper_pv", *OUTPUTS):
            self.equal.side_effect = lambda a, b: b[1] != key
            self.verify.reset_mock()
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "local bitwise mismatch"):
                self.invoke()
            self.assertEqual(self.verify.call_count, 8)
        self.equal.side_effect = None
        self.verify.side_effect = [(True, {})] * 6 + [(False, {})]
        with self.assertRaisesRegex(RuntimeError, "parity.*route_hw"):
            self.invoke()
        self.verify.side_effect = None
        self.verify.return_value = True, {}
        with self.assertRaisesRegex(RuntimeError, "missing or ambiguous route"):
            self.invoke()
        self.build.assert_not_called()

    def test_invalid_cross_bindings_rejected_before_allocation(self):
        x, y = (m.PvStore(Buffer(base, 90 << 20), 3, base) for base in (PAGE, 64 * PAGE))
        weights = [fx.original_weights() for _ in range(16)]
        route = (129, m.Experiment("route_hw"), weights)
        local = m.Experiment("pv_hi_hw")
        with mock.patch.object(m, "_cold_activation_set") as allocate:
            for fn, exp, sets in ((129, local, weights), (130, local, weights.copy()),
                                  (130, local._replace(scratch=y), weights), (130, m.Experiment("aid_hw"), weights),
                                  (130, local._replace(reverse=True, pv_identity=True), weights)):
                with self.assertRaises(ValueError):
                    m._cross_pair(None, dict(A=route, B=(fn, exp, sets)), DEVICE, 8, scratch_stores=(x, y))
            roles = dict(A=route, B=(130, local, weights))
            for stores in (None, (x,), (x, x), (m.PageStore(x.data, 3), y), (x._replace(bits=True), y)):
                with self.assertRaises(ValueError):
                    m._cross_pair(None, roles, DEVICE, 8, scratch_stores=stores)
            with mock.patch.object(weights[-1]["wq_b_s"], "ptr", y.base - 1), self.assertRaisesRegex(ValueError, "overlaps"):
                m._cross_pair(None, roles, DEVICE, 8, scratch_stores=(x, y))
            allocate.assert_not_called()

    def test_real_cross_rebinds_roles_after_graph_retirement(self):
        acts, originals, trace = [], [], []

        def build(*args, **kwargs):
            self.assertEqual(self.verify.call_count, 25)
            wt = fx.original_weights()
            originals.append(wt)
            return wt

        def activate(device, bm, rows, seq, exp):
            self.assertEqual((device, bm, rows, seq, exp.mode), (DEVICE, 128, 128, 8, "pv_hi_hw"))
            act = fx.activation()
            act.update(scratch=exp.scratch.data, _aid_scratch=exp.scratch)
            act["win_kv"].copy_ = lambda src: trace.append("swap")
            acts.append(act)
            return act

        def capture(shim, fn, bm, rows, sets, device, seq, *, threads, experiment, act):
            # Inspect mutable tags now, not via call_args after the second phase.
            comparison, k = divmod(graph.call_count - 1, 4)
            a, b = list(CASES.values())[comparison]
            role = (a, b, b, a)[k]
            endpoint = self.verify.call_args_list[7 + 6 * (k % 2)].kwargs["experiment"].scratch
            bound = None if role == "route" else endpoint
            self.assertIs(act, acts[2 * comparison + k % 2])
            self.assertIs(act["scratch"], endpoint.data)
            self.assertIs(act["_aid_scratch"], bound)
            self.assertIs(experiment.scratch, bound)
            self.assertEqual((fn, bm, rows, threads, seq), (129 if bound is None else 130, 128, 128, 512, 8))
            self.assertIs(experiment.reverse, role == "remote")
            self.assertIs(experiment.pv_identity, role == "identity")
            self.assertIs(sets, graph.call_args_list[0].args[4])
            word = {"route": 0, "local": endpoint.bits, "remote": endpoint.bits ^ 0xffff,
                    "identity": endpoint.bits | 0x10000}[role]
            for wt, original in zip(sets, originals, strict=True):
                self.assertIs(wt, original)
                buf = m.pack_mono_kernarg(act, wt, bm, experiment=experiment)
                self.assertEqual(struct.unpack_from("<Q", buf, 31 * 8)[0], endpoint.base)
                self.assertEqual(buf[284:], struct.pack("<I", word))
            trace.append("capture")
            leg = mock.Mock(act=act, timed_hw=(0x487, (1, 16)))
            leg.time_block.return_value = (100., 100.)
            leg.post_replay_clock.return_value = (2., 2.4)
            leg.graph.reset.side_effect = lambda: trace.append("reset")
            return leg

        self.build.side_effect = build
        with mock.patch.object(m, "_cold_activation_set", side_effect=activate), \
                mock.patch.object(m, "_ColdGraph", side_effect=capture) as graph:
            result = self.invoke()
        json.dumps(result, allow_nan=False)
        self.assertIs(result["qualified"], True)
        self.assertEqual(result["exclusions"], [])
        self.assertEqual(self.build.call_args_list, [mock.call(DEVICE, seed=1000 + i, include_dq=False) for i in range(16)])
        self.place.assert_not_called()
        self.assertEqual(trace, (["capture"] * 2 + ["reset"] * 2 + ["swap"] * 2 + ["capture"] * 2 + ["reset"] * 2) * 5)
        self.assertEqual(list(result["comparisons"]), list(CASES))
        self.assertEqual(list(result["observations"]),
                         ["before_probes", "after_probes", "before_rotations", "after_rotations", "end"])
        for name, roles in CASES.items():
            report = result["comparisons"][name]
            self.assertEqual(report["roles"], dict(zip("AB", roles)))
            self.assertEqual((report["n_pairs"], report["n_replays"], report["rotations"]), (16, 6, 16))
            self.assertEqual(len(report["crossed_change_pct"]), 8)
            for label, role in zip("AB", roles):
                self.assertEqual(report[label]["kernel"], ROUTE if role == "route" else PV)
                self.assertIs(report[label]["pv_identity"], role == "identity")
                self.assertIs(report[label]["reverse"], role == "remote")
                self.assertEqual([p[label]["endpoint"] for p in report["pairs"]],
                                 ["X"] * 8 + ["Y"] * 8 if label == "A" else ["Y"] * 8 + ["X"] * 8)

    @staticmethod
    def reports(aa):
        # Exercise exact gate boundaries independently of floating-point ratio rounding.
        return [dict(comparison=name, median_abs_crossed_change_pct=aa if name == "route_aa" else 2.,
                     pairs=[dict(A=dict(event_us=130.), B=dict(event_us=130.)) for _ in range(16)]) for name in CASES]

    def test_quality_excludes_whole_process_without_trimming_or_retry(self):
        for aa, spike in ((1., None), (1., "B"), (1.01, None), (1.01, "A")):
            reports = self.reports(aa)
            expected = []
            if aa > 1:
                expected.append(dict(comparison="route_aa", reason="median_abs_crossed_change_pct_gt_1"))
            if spike:
                reports[1]["pairs"][-1][spike]["event_us"] = 130.01
                expected.append(dict(comparison="route_vs_identity", reason="event_us_gt_130"))
            self.observe.reset_mock()
            with self.subTest(aa=aa, spike=spike), mock.patch.object(m, "_cross_pair", side_effect=reports) as cross:
                result = self.invoke()
            self.assertEqual(cross.call_count, 5)
            self.assertEqual(self.observe.call_count, 5)
            self.assertIn("end", result["observations"])
            self.assertIs(result["qualified"], not expected)
            self.assertEqual(result["exclusions"], expected)
            self.assertEqual(list(result["comparisons"]), list(CASES))
            for report in reports:
                name = report["comparison"]
                self.assertEqual(result["comparisons"][name], dict(report, roles=dict(zip("AB", CASES[name]))))
                self.assertEqual(len(report["pairs"]), 16)
            if spike:
                self.assertEqual(result["comparisons"]["route_vs_identity"]["pairs"][-1][spike]["event_us"], 130.01)

    def test_noise_cannot_hide_final_counterexample_or_real_failure(self):
        bad = fx.observation()
        bad["replay"][-1]["decision"] = "counterexample"
        self.observe.side_effect = [fx.observation() for _ in range(4)] + [bad]
        with mock.patch.object(m, "_cross_pair", side_effect=self.reports(2.)) as cross, \
                self.assertRaises(cal.CalibrationUnavailable):
            self.invoke()
        self.assertEqual(cross.call_count, 5)
        self.observe.side_effect = lambda *a, **kw: fx.observation()
        for failure in (RuntimeError("HIP"), RuntimeError("invalid HW route history"), RuntimeError("timer mismatch"),
                        cal.CalibrationUnavailable("bad queue")):
            self.observe.reset_mock()
            with mock.patch.object(m, "_cross_pair", side_effect=[self.reports(2.)[0], failure]) as cross, \
                    self.assertRaises(type(failure)) as raised:
                self.invoke()
            self.assertIs(raised.exception, failure)
            self.assertEqual(cross.call_count, 2)
            self.assertEqual(self.observe.call_count, 4)


if __name__ == "__main__":
    unittest.main()
