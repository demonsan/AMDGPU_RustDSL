"""Host-only contracts for the measured, split BM128 comparison."""

import ctypes
import importlib.util
import json
import sys
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock


TOOLS = Path(__file__).resolve().parents[2] / "tools/mi450"


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Device = namedtuple("Device", "type index")
DEVICE = Device("cuda", 0)
with mock.patch.dict(sys.modules, torch=mock.MagicMock(device=Device)):
    m = load("g1250_fam_attn_mono")
    cal = load("g1250_mono_calibrate")
    sys.modules.update(g1250_fam_attn_mono=m, g1250_mono_calibrate=cal)
    dynamic = load("g1250_mono_dynamic")
PAGE = m.queue.PAGE
AID = m.kernel_symbol(128, mode="aid_hw")
ROUTE = m.kernel_symbol(128, mode="route_hw")


def observation():
    def row(i, **index):
        v = (0, 1, 16, 32, 48)[i % 5]
        labels = [cal._predicted_bit(v, c) for c in range(16)]
        mask = sum(labels[c] << c for c in range(4)) * 17
        return dict(index, v=v, labels=labels, predicted_f=mask, observed_f=mask,
                    decision="match", reason=None, wave_mismatches=0, wg_mismatches=0)

    return dict(smoke=dict(v=1, labels=[1]), direct=[row(i, sample=i) for i in range(4)],
                replay=[row(i, replay=i // 16, node=i % 16) for i in range(64)])


class Buffer:
    dtype = m.torch.uint8
    device = DEVICE

    def __init__(self, ptr=None, size=256):
        self.ptr = id(self) if ptr is None else ptr
        self.nbytes = size

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return True

    def numel(self):
        return self.nbytes

    def __getitem__(self, key):
        return Buffer(self.ptr + key.start, key.stop - key.start)


class DynamicTests(unittest.TestCase):
    def setUp(self):
        self.handles = {m.kernel_symbol(bm): bm for bm in (16, 48, 80, 96, 128)}
        self.handles[AID] = ctypes.c_void_p(129)
        self.handles[ROUTE] = ctypes.c_void_p(130)
        self.cuda = m.torch.cuda
        self.cuda.current_device.return_value = 0
        self.cuda.is_current_stream_capturing.return_value = False
        self.cuda.current_stream.return_value = object()
        m.torch.Tensor = Buffer
        self.addr = 0

        def allocate(size, **kwargs):
            self.addr += 128 << 20
            return Buffer(self.addr + 7, size)

        def read(window):
            phase = [i % 2 for i in range(window.nbytes // PAGE)]
            self.probe.evidence.append(dict(label_xor=1, phase=phase.copy(), weak=0, agree=[1.] * 8))
            return phase, 0, [1.] * 8, 4

        def place(wt, store):
            return dict(wt, _aid_weights=store, wo_a_w=store.data[0:16 * PAGE],
                        wo_a_s=store.data[16 * PAGE:16 * PAGE + 32768])

        def patch(obj, name, **kwargs):
            p = mock.patch.object(obj, name, **kwargs)
            self.addCleanup(p.stop)
            return p.start()

        self.probe = mock.Mock(evidence=[], side_effect=read)
        self.loader = patch(cal, "load_probe", return_value=self.probe)
        self.observe = patch(cal, "observe_dynamic", side_effect=lambda *a, **kw: observation())
        self.empty = patch(m.torch, "empty", side_effect=allocate)
        self.verify = patch(m, "verify_bucket", return_value=(True, {"cos": 1.0}))
        self.build = patch(m, "build_weight_set", side_effect=lambda *a, **kw: {k: Buffer() for k in m.LAUNCH_WEIGHT_KEYS})
        self.place = patch(m, "place_weights", side_effect=place)
        self.cross = mock.Mock(side_effect=lambda *a, **kw: {"comparison": kw["comparison"]})

    def invoke(self, **kwargs):
        with mock.patch.object(m, "_cross_pair", self.cross):
            return dynamic.run_placed("shim", self.handles, DEVICE, "observer", "probe", **kwargs)

    def assert_route_verification(self, result, seq):
        self.assertEqual(self.verify.call_count, 19)
        self.assertEqual(self.verify.call_args_list[6], mock.call(
            "shim", self.handles[ROUTE], 128, 128, DEVICE, seq_len=seq,
            experiment=m.Experiment("route_hw"), adversarial=False))
        self.assertEqual(result["verification"]["route_hw"], dict(
            bm=128, m=128, seq_len=seq, adversarial=False, metrics=self.verify.return_value[1]))

    def test_verify_only_windows_and_parity(self):
        result = self.invoke(verify_only=True)
        json.dumps(result, allow_nan=False)
        self.loader.assert_called_once_with("probe")
        self.assertEqual(self.observe.call_args_list, [mock.call("observer", DEVICE, samples=4, graph_nodes=16)] * 3)
        row = result["observations"]["before_probes"]["replay"][0]
        self.assertEqual((row["v"], row["observed_f"], row["predicted_f"]), (0, 0x00, 0x00))
        self.assertNotIn("comparisons", result)
        self.build.assert_not_called()
        self.cross.assert_not_called()
        calls = self.verify.call_args_list
        self.assert_route_verification(result, None)
        self.assertEqual([c.args[1:4] for c in calls[:6]], [(16, 16, 16), (48, 48, 36), (80, 80, 72),
                                                          (96, 96, 96), (48, 48, 35), (128, 128, 128)])
        self.assertTrue(calls[4].kwargs["adversarial"])
        self.assertIsNone(calls[5].kwargs["seq_len"])
        legs = []
        for i in range(2):
            batch = calls[7 + 6 * i:13 + 6 * i]
            self.assertEqual([(c.args[3], c.kwargs["seq_len"]) for c in batch],
                             [(128, None), (128, 4), (128, 2), (128, 1), (97, 6), (96, 6)])
            exp = batch[0].kwargs["experiment"]
            legs.append(exp)
            self.assertIs(exp.reverse, bool(i))
            self.assertTrue(all(c.args[1] is self.handles[AID] and c.kwargs["experiment"] is exp for c in batch))
        self.assertIsNot(legs[0].scratch, legs[1].scratch)
        self.assertIs(legs[0].weights, legs[1].weights)
        windows = [c.args[0] for c in self.probe.call_args_list]
        self.assertEqual(len(windows), 6)
        for i, store in enumerate((legs[0].scratch, legs[1].scratch, *legs[0].weights)):
            first, repeat = windows[2 * i:2 * i + 2]
            self.assertIs(first, repeat)
            self.assertEqual(first.ptr, store.data.ptr + (80 << 20 if i < 2 else 0))
            self.assertEqual(first.nbytes, (3 if i < 2 else 17) * PAGE)
        self.assertEqual(result["weights"][0][1]["phase"], [0, 1] * 8 + [0])

    def test_crossed_roles_and_repack_after_parity(self):
        order = mock.Mock()
        order.attach_mock(self.verify, "verify")
        order.attach_mock(self.build, "build")
        result = self.invoke(seq_len=2)
        json.dumps(result, allow_nan=False)
        self.assertEqual(self.verify.call_args_list[5].kwargs["seq_len"], 2)
        self.assert_route_verification(result, 2)
        self.assertEqual([c[0] for c in order.mock_calls], ["verify"] * 19 + ["build"] * 16)
        self.assertEqual(self.build.call_args_list, [mock.call(DEVICE, seed=1000 + i, include_dq=False) for i in range(16)])
        self.assertEqual(self.place.call_count, 16)
        self.assertEqual(self.probe.call_count, 36)
        calls = self.cross.call_args_list
        labels = ["stock_aa", "forward_aa", "forward_vs_reverse", "stock_vs_forward", "route_vs_forward"]
        self.assertEqual([c.kwargs["comparison"] for c in calls], labels)
        self.assertEqual(list(result["comparisons"]), labels)
        stock, forward, reverse = calls[0].args[1]["A"], calls[1].args[1]["A"], calls[2].args[1]["B"]
        route = calls[4].args[1]["A"]
        self.assertEqual(stock[0], self.handles[m.kernel_symbol(128)])
        self.assertIs(stock[1], m.STOCK)
        self.assertIs(route[0], self.handles[ROUTE])
        self.assertEqual(route[1], m.Experiment("route_hw"))
        self.assertIs(route[2], stock[2])
        self.assertIs(forward[0], self.handles[AID])
        self.assertIs(reverse[0], forward[0])
        self.assertEqual(forward[1], m.Experiment("aid_hw", weights=reverse[1].weights))
        self.assertIs(reverse[1].reverse, True)
        self.assertIs(reverse[2], forward[2])
        for i, wt in enumerate(forward[2]):
            self.assertIs(route[2][i], self.place.call_args_list[i].args[0])
            self.assertNotIn("_aid_weights", route[2][i])
            self.assertIs(wt["_aid_weights"], forward[1].weights[i])
            self.assertIs(wt["wo_b_w"], stock[2][i]["wo_b_w"])
        roles = ((stock, stock), (forward, forward), (forward, reverse), (stock, forward), (route, forward))
        scratch = calls[0].kwargs["scratch_stores"]
        for i, store in enumerate(scratch):
            self.assertIs(store, self.verify.call_args_list[7 + 6 * i].kwargs["experiment"].scratch)
            self.assertEqual(store.data.ptr % PAGE, 0)
        for call, (a, b) in zip(calls, roles, strict=True):
            self.assertEqual(call.args[2:], (DEVICE, 2))
            self.assertIs(call.args[1]["A"], a)
            self.assertIs(call.args[1]["B"], b)
            self.assertIs(call.kwargs["scratch_stores"], scratch)

    def test_route_cross_swaps_metadata_not_backing(self):
        self.invoke(seq_len=4)
        call = self.cross.call_args
        roles, scratch = call.args[1], call.kwargs["scratch_stores"]
        positions = [Buffer(), Buffer()]
        captures = []

        def activate(device, bm, rows, seq, exp):
            i = len(acts)
            self.assertIs(exp.scratch, scratch[i])
            exp.scratch.data.zero_ = mock.Mock()
            act = {key: mock.Mock(spec=["zero_", "copy_"]) for key in
                   ("win_kv", "win_kv_init", "h_out", "x_ffn", "gates_out", "sync_ctr")}
            act.update(scratch=exp.scratch.data, positions=positions[i], _aid_scratch=exp.scratch,
                       _hw=exp.mode in m.queue.HW_MODES, _kcluster=False)
            acts.append(act)
            return act

        def capture(shim, fn, bm, rows, weights, device, seq, *, threads, experiment, act):
            # Inspect tags at capture time: phase two mutates the same activation dictionaries.
            i = len(captures) % 2
            label = "ABBA"[len(captures)]
            captures.append(label)
            tag = None if label == "A" else scratch[i]
            self.assertIs(act, acts[i])
            self.assertIs(act["positions"], positions[i])
            self.assertIs(act["scratch"], scratch[i].data)
            self.assertIs(act["_aid_scratch"], tag)
            self.assertIs(act["_hw"], True)
            self.assertIs(fn, roles[label][0])
            self.assertIs(weights, roles[label][2])
            self.assertEqual(experiment, roles[label][1]._replace(scratch=tag))
            graph = mock.Mock(act=act, timed_hw=(len(captures), [label]))
            graph.time_block.return_value = (10., 10.)
            graph.post_replay_clock.return_value = (1., 2.)
            return graph

        acts = []
        with mock.patch.object(m, "_cold_activation_set", side_effect=activate), \
                mock.patch.object(m, "_ColdGraph", side_effect=capture):
            report = m._cross_pair(*call.args, **call.kwargs, n_pairs=4)
        self.assertEqual(report["comparison"], "route_vs_forward")
        self.assertEqual((report["A"]["kernel"], report["B"]["kernel"]), (ROUTE, AID))
        self.assertEqual([p["order"] for p in report["pairs"]], ["AB", "BA", "BA", "AB"])
        for i, pair in enumerate(report["pairs"]):
            for label, endpoint, tag in zip("AB", "XY" if i < 2 else "YX", (1, 2) if i < 2 else (4, 3)):
                self.assertEqual(pair[label]["endpoint"], endpoint)
                self.assertEqual(pair[label]["hw_last_timed_tag"], tag)
                self.assertEqual(pair[label]["hw_cumulative_seen_keys"], [label])
        encoded = json.dumps(report, allow_nan=False)
        for ptr in m._pair_pointers(acts).values():
            self.assertNotIn(str(ptr), encoded)
            self.assertNotIn(hex(ptr), encoded)

    def test_invalid_dispatch_evidence(self):
        for change in (dict(v=True), dict(v=2), dict(v_histogram={}), dict(node=14), dict(observed_f=0),
                       dict(predicted_f=0), dict(labels=[0] * 16), dict(wave_mismatches=1), dict(wg_mismatches=1)):
            report = observation()
            report["replay"][-1].update(change)
            with self.subTest(change=change), self.assertRaises(cal.CalibrationUnavailable):
                dynamic._check_observation(report)
        for path in ("direct", "replay"):
            report = observation()
            report[path].pop()
            with self.assertRaises(cal.CalibrationUnavailable):
                dynamic._check_observation(report)

    def test_final_counterexample_discards_timing(self):
        bad = observation()
        bad["direct"][3]["decision"] = "counterexample"
        self.observe.side_effect = [observation() for _ in range(4)] + [bad]
        with self.assertRaises(cal.CalibrationUnavailable):
            self.invoke()
        self.assertEqual(self.cross.call_count, 5)

    def test_bad_probe_or_store_stops_before_launch(self):
        read = self.probe.side_effect
        for fault in ("stale", "basis", "flip", "alias"):
            def corrupt(window):
                result = read(window)
                if fault == "stale":
                    self.probe.evidence.pop()
                elif fault == "basis":
                    self.probe.evidence[-1]["label_xor"] = 0
                elif fault == "flip" and self.probe.call_count == 2:
                    result[0][0] ^= 1
                    self.probe.evidence[-1]["phase"] = result[0].copy()
                return result

            self.probe.reset_mock()
            self.probe.side_effect = corrupt
            if fault == "alias":
                self.empty.side_effect = lambda size, **kw: Buffer(PAGE, size)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.invoke(verify_only=True)
            self.verify.assert_not_called()

    def test_failed_route_parity_stops_both_modes(self):
        for verify_only in (True, False):
            self.verify.side_effect = [(True, {})] * 6 + [(False, {})]
            with self.subTest(verify_only=verify_only), self.assertRaisesRegex(RuntimeError, "parity.*route_hw"):
                self.invoke(verify_only=verify_only)
            self.assertIs(self.verify.call_args.args[1], self.handles[ROUTE])
        self.build.assert_not_called()
        self.cross.assert_not_called()

    def test_mismatched_rotation_and_failed_parity(self):
        self.verify.side_effect = [(True, {})] * 18 + [(False, {})]
        with self.assertRaisesRegex(RuntimeError, "parity"):
            self.invoke()
        self.build.assert_not_called()
        self.verify.side_effect = None
        place = self.place.side_effect
        for key in ("_aid_weights", "wo_b_s"):
            self.place.side_effect = lambda wt, s: {**place(wt, s), key: object()}
            with self.assertRaises(ValueError):
                self.invoke()
        self.cross.assert_not_called()

    def test_ticket_error_propagates_without_retry(self):
        for index in (0, 4):
            self.cross.reset_mock()
            self.cross.side_effect = [{}] * index + [RuntimeError("barrier counts")]
            with self.subTest(index=index), self.assertRaisesRegex(RuntimeError, "barrier counts"):
                self.invoke()
            self.assertEqual(self.cross.call_count, index + 1)

    def test_preconditions(self):
        for name in tuple(self.handles):
            with self.subTest(missing=name), mock.patch.dict(self.handles), self.assertRaises(ValueError):
                del self.handles[name]
                self.invoke()
        for name, fn in ((AID, ctypes.c_void_p()), (AID, ctypes.c_void_p(128)),
                         (ROUTE, ctypes.c_void_p()), (ROUTE, ctypes.c_void_p(128)), (ROUTE, 129)):
            with self.subTest(name=name, fn=fn), mock.patch.dict(self.handles, {name: fn}), self.assertRaises(ValueError):
                self.invoke()
        with mock.patch.dict(self.handles, {AID + "_reverse": 131}), self.assertRaises(ValueError):
            self.invoke()
        with mock.patch.object(self.cuda, "current_device", return_value=1), self.assertRaises(ValueError):
            self.invoke()
        with self.assertRaises(ValueError):
            self.invoke(seq_len=True)
        with mock.patch.object(self.cuda, "is_current_stream_capturing", return_value=True), self.assertRaises(RuntimeError):
            self.invoke()
        with mock.patch.object(self.cuda, "current_stream", side_effect=[1, 2]), self.assertRaises(RuntimeError):
            self.invoke()
        self.observe.assert_not_called()
