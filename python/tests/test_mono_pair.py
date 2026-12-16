"""Host-only tests for the opt-in BM128 paired launcher."""

import ctypes
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path
from typing import NamedTuple
from unittest import mock


def launcher():
    path = Path(__file__).resolve().parents[2] / "tools/mi450/g1250_fam_attn_mono.py"
    spec = importlib.util.spec_from_file_location("attn_mono", path)
    mono = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, torch=mock.MagicMock()):
        spec.loader.exec_module(mono)
    return mono


class Device(NamedTuple):
    type: str
    index: int | None


class Buffer:
    """Distinct fake tensor addresses for the real kernarg packer."""
    device = Device("cuda", 0)
    nbytes = 90 << 20

    def __init__(self):
        self.ptr = id(self)

    def data_ptr(self):
        return self.ptr


def activation():
    keys = ("h_in", "sub_prev", "pre_mix", "post_mix", "comb_mix", "cos_sin", "positions", "kv_pool",
            "kv_idx_p", "win_kv_init", "win_kv", "kv_idx_w", "swa_slots", "h_out", "x_ffn", "gates_out",
            "scratch", "sync_ctr")
    act = {key: Buffer() for key in keys}
    act.update(m_rows=128, kv_rows=32768, win_rows=4096, max_pos=4096, sm_scale=0.044, _kcluster=False)
    for key in ("h_out", "x_ffn", "gates_out", "scratch", "sync_ctr"):
        act[key].zero_ = mock.Mock()
    act["win_kv"].copy_ = mock.Mock()
    act["h_out"].abs = mock.Mock()
    act["h_out"].abs().max().item.return_value = 1.0
    act["sync_ctr"].tolist = mock.Mock()
    return act


class PairTests(unittest.TestCase):
    def setUp(self):
        self.mono = launcher()
        self.mono.torch.device = Device
        self.mono.torch.Tensor = Buffer
        self.mono.torch.cuda.current_device.return_value = 0
        self.stock_fn = ctypes.c_void_p(0x1000)
        self.candidate_fn = ctypes.c_void_p(0x2000)
        self.weights = [{key: Buffer() for key in self.mono.LAUNCH_WEIGHT_KEYS} for _ in range(16)]
        self.acts = [activation(), activation()]
        self.mono.build_activation_set = mock.Mock()
        self.shim = mock.Mock()
        self.shim.mono_launch_cluster.return_value = 0

    def measure(self, **options):
        candidate = options.get("experiment", self.mono.STOCK).mode
        other = self.candidate_fn if candidate else ctypes.c_void_p(self.stock_fn.value)
        args = dict(stock_fn=self.stock_fn, other_fn=other, weight_sets=self.weights,
                    device=Device("cuda", 0), seq_len=4, n_pairs=4, n_replays=2)
        self.mono.build_activation_set.side_effect = self.acts
        return self.mono.measure_bm128_pair(self.shim, **{**args, **options})

    def test_complete_blocks_and_independent_tickets(self):
        mono = self.mono
        trace, graphs, events = [], [], []
        # Direct warmup, reset, three rotations, then two (timed + proxy) blocks per phase.
        totals = [2, 48, 80, 96, 128, 144]
        stock = [16, 0] * 4 + [8, 8] * 3 + [16, 0] * 2
        local = [16, 0] * 3 + [8, 8] * 3 + [16, 0] * 2 + [0, 0]
        self.acts[1]["_kcluster"] = True
        for act, layouts in zip(self.acts, ((stock, local), (local, stock))):
            act["sync_ctr"].tolist.side_effect = [[n * x for x in layout] + [0] * 46
                                                 for layout in layouts for n in totals]
            act["win_kv"].copy_.side_effect = lambda src: trace.append("W")
            for key, tag in zip(("h_out", "x_ffn", "gates_out", "scratch", "sync_ctr"), "HXGST"):
                act[key].zero_.side_effect = lambda tag=tag: trace.append(tag)

        # Capture order X,Y in both halves: stock, candidate, candidate, stock.
        for label, elapsed_ms in zip("ABBA", ([4, 12], [6, 6], [3, 16], [12, 4])):
            graph = mock.Mock()
            graph.replay.side_effect = lambda leg=label: trace.append(leg)
            graph.reset.side_effect = lambda: trace.append("R")
            graphs.append(graph)
            start, end = mock.Mock(), mock.Mock()
            start.record.side_effect = lambda: trace.append("[")
            end.record.side_effect = lambda: trace.append("]")
            start.elapsed_time.side_effect = elapsed_ms
            events.extend([start, end])

        def sample(stream, buf, sclk, maximum):
            trace.append("!")
            ctypes.cast(sclk, ctypes.POINTER(ctypes.c_double))[0] = 2.0
            ctypes.cast(maximum, ctypes.POINTER(ctypes.c_double))[0] = 2.4
            return 0

        snapshots = []
        pack = mono.pack_mono_kernarg

        def record_pack(act, wt, **kwargs):
            if wt is self.weights[0]:
                trace.append("D")  # About to start the direct warmup.
                snapshots.append({k: v.data_ptr() for k, v in act.items() if isinstance(v, Buffer)})
            return pack(act, wt, **kwargs)

        mono.pack_mono_kernarg = mock.Mock(side_effect=record_pack)
        mono.check_sync = mock.Mock(wraps=mono.check_sync)
        mono.torch.cuda.synchronize.side_effect = lambda: trace.append("|")
        mono.torch.cuda.CUDAGraph.side_effect = graphs
        mono.torch.cuda.Event.side_effect = events
        mono.torch.zeros.return_value.data_ptr.return_value = 1
        mono.time = mock.Mock()
        mono.time.perf_counter.side_effect = [0, .004, 0, .006, 0, .006, 0, .012,
                                              0, .003, 0, .012, 0, .004, 0, .016]
        self.shim.mono_sample_sclk_ghz.side_effect = sample
        variant = mono.Experiment("kcluster")
        report = self.measure(experiment=variant)
        # | synchronizes, R retires a graph, [ ] enclose events, ! samples the clock.
        warm_a, warm_b = "D|TH|AAA|", "D|TH|BBB|"
        ab, ba = "|[AA]A!|[BB]B!", "|[BB]B!|[AA]A!"
        self.assertEqual("".join(trace),
                         "|" + warm_a + warm_b + ab + ba + "|RR" + "WHXGST" * 2 +
                         "|" + warm_b + warm_a + ba + ab + "|RR")
        self.assertEqual(snapshots[:2], snapshots[2:])
        self.assertTrue(set(snapshots[0].values()).isdisjoint(snapshots[1].values()))
        for graph in graphs:
            graph.reset.assert_called_once_with()
        self.assertEqual(report["comparison"], "A/B")
        self.assertEqual([(p["phase"], p["order"], p["A"]["endpoint"], p["B"]["endpoint"]) for p in report["pairs"]],
                         [(1, "AB", "X", "Y"), (1, "BA", "X", "Y"), (2, "BA", "Y", "X"), (2, "AB", "Y", "X")])
        self.assertEqual(report["B"]["kernel"], mono.kernel_symbol(128, mode="kcluster"))
        self.assertEqual(report["pairs"][1]["A"]["post_replay_sclk_ghz"], 2.0)
        self.assertEqual(report["A"]["median_us"], 250)
        self.assertEqual(report["B"]["median_us"], 187.5)
        self.assertEqual(report["A"]["p95_block_mean_us_per_dispatch"], 375)
        # Paired median zero, whereas ratio of medians would give -25%.
        self.assertEqual([p["change_pct"] for p in report["pairs"]], [50, -50, -75, 300])
        self.assertEqual(report["median_paired_change_pct"], 0)
        self.assertEqual(report["median_abs_paired_change_pct"], 62.5)
        self.assertEqual(report["phase_median_change_pct"], [0, 112.5])
        low, high = 100 * (math.sqrt(.375) - 1), 100 * (math.sqrt(2) - 1)
        self.assertEqual(report["crossed_change_pct"], [low, high])
        self.assertAlmostEqual(report["median_crossed_change_pct"], (low + high) / 2)
        self.assertAlmostEqual(report["median_abs_crossed_change_pct"], (high - low) / 2)
        text = json.dumps(report, allow_nan=False)
        self.assertEqual(mono.build_activation_set.call_count, 2)
        for i, exp in enumerate((mono.STOCK, variant)):
            opts = mono.build_activation_set.call_args_list[i].kwargs
            self.assertEqual((opts["bm"], opts["m_rows"], opts["seed"], opts["seq_len"]), (128, 128, 828, 4))
            self.assertEqual(opts["experiment"], exp)
            act = self.acts[i]
            for ptr in snapshots[i].values():
                self.assertNotIn(str(ptr), text)
            act["win_kv"].copy_.assert_called_once_with(act["win_kv_init"])
            for key in ("x_ffn", "gates_out", "scratch"):
                act[key].zero_.assert_called_once_with()
            for key in ("sync_ctr", "h_out"):
                self.assertEqual(act[key].zero_.call_args_list, [mock.call()] * 3)
            self.assertEqual([c.args[1] for c in mono.check_sync.call_args_list if c.args[0] is act], totals * 2)
        self.assertEqual(mono.pack_mono_kernarg.call_count, 64)
        for i, exp in enumerate((mono.STOCK, variant, variant, mono.STOCK)):
            for j, wt in enumerate(self.weights):
                call = mono.pack_mono_kernarg.call_args_list[16 * i + j]
                self.assertIs(call.args[0], self.acts[i % 2])
                self.assertIs(call.args[1], wt)
                self.assertEqual(call.kwargs["experiment"], exp)
        launches = self.shim.mono_launch_cluster.call_args_list
        self.assertEqual([c.args[0] for c in launches], [self.stock_fn] * 18 + [self.candidate_fn] * 36 + [self.stock_fn] * 18)
        for c in launches:
            self.assertEqual((*c.args[1:4], c.args[-1]), (256, 512, 16, 288))

    def test_crossing_cancels_endpoint_and_position_bias(self):
        mono = self.mono
        for exp, effect in ((mono.STOCK, 1.0), (mono.Experiment("gl2"), .98)):
            with self.subTest(mode=exp.mode):
                positions = iter([1.0, 1.05] * 4)

                def capture(shim, fn, *args, act, **kwargs):
                    leg = mock.Mock()
                    base = 100 if act is self.acts[0] else 120
                    if fn.value == self.candidate_fn.value:
                        base *= effect

                    def time_block(replays):
                        event = base * next(positions)
                        return event, event if fn.value == self.stock_fn.value else event * 1.03

                    leg.time_block.side_effect = time_block
                    leg.post_replay_clock.return_value = (2, 2.4)
                    return leg

                with mock.patch.object(mono, "_ColdGraph", side_effect=capture):
                    report = self.measure(experiment=exp)
                self.assertEqual(report["comparison"], "A/A" if exp == mono.STOCK else "A/B")
                self.assertGreater(report["phase_median_change_pct"][0], 0)
                self.assertLess(report["phase_median_change_pct"][1], 0)
                self.assertEqual(len(report["crossed_change_pct"]), 2)
                for change in report["crossed_change_pct"]:
                    self.assertAlmostEqual(change, 100 * (effect - 1))

    def test_scope_before_capture(self):
        mono = self.mono
        mono._ColdGraph = mock.Mock()
        for bad in (dict(seq_len=6), *(dict(n_pairs=n) for n in (-4, 0, 2, 3, 6, 4.0, True)), dict(n_replays=0),
                    dict(weight_sets=self.weights[:-1]), dict(weight_sets=[self.weights[0]] * 16),
                    dict(weight_sets=[dict(self.weights[0], _aid_weights=object()), *self.weights[1:]]),
                    dict(experiment=mono.Experiment("route", (2, 0))), dict(experiment=mono.Experiment("aid")),
                    dict(experiment=mono.Experiment("s5", scratch=object()))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.measure(**bad)
        mono.build_activation_set.assert_not_called()
        mono._ColdGraph.assert_not_called()

    def test_wrong_device_rejected_before_probe_load_or_pair_allocation(self):
        for device in (None, "cuda:0", Device("cpu", 0), Device("cuda", None), Device("cuda", 1)):
            with self.subTest(device=device):
                with self.assertRaisesRegex(ValueError, "current CUDA device"):
                    self.mono.verify_cluster_launch(self.shim, "probe.co", device)
                with self.assertRaisesRegex(ValueError, "current CUDA device"):
                    self.measure(device=device)
        self.shim.mono_load_fn.assert_not_called()
        self.shim.mono_launch_cluster.assert_not_called()
        self.mono.build_activation_set.assert_not_called()

    def test_handle_binding_before_allocation(self):
        candidate = self.mono.Experiment("gl2")
        for bad in (None, ctypes.c_void_p(), 0, -1, True, "stock", 1 << (8 * ctypes.sizeof(ctypes.c_void_p))):
            with self.subTest(handle=bad):
                with self.assertRaisesRegex(ValueError, "function handle"):
                    self.measure(stock_fn=bad)
                with self.assertRaisesRegex(ValueError, "function handle"):
                    self.measure(other_fn=bad, experiment=candidate)
        with self.assertRaisesRegex(ValueError, "function address"):
            self.measure(other_fn=self.candidate_fn)
        with self.assertRaisesRegex(ValueError, "function address"):
            self.measure(other_fn=ctypes.c_void_p(self.stock_fn.value), experiment=candidate)
        self.mono.build_activation_set.assert_not_called()

    def test_weight_guards_before_allocation(self):
        last = self.weights[-1]
        for key in self.mono.LAUNCH_WEIGHT_KEYS:
            with self.subTest(key=key), mock.patch.object(last[key], "ptr", self.weights[0][key].ptr):
                with self.assertRaisesRegex(ValueError, "distinct non-null address"):
                    self.measure()
        with mock.patch.object(last["attn_sink"], "ptr", self.weights[0]["hc_attn_sb"].ptr):
            with self.assertRaisesRegex(ValueError, "distinct non-null address"):
                self.measure()
        with mock.patch.object(last["wo_a_s"], "ptr", 0):
            with self.assertRaisesRegex(ValueError, "distinct non-null address"):
                self.measure()
        with mock.patch.object(last["hc_ffn_sb"], "device", Device("cuda", 1)):
            with self.assertRaisesRegex(ValueError, "weight hc_ffn_sb on"):
                self.measure()
        with mock.patch.dict(last):
            del last["wq_b_s"]
            with self.assertRaisesRegex(ValueError, "weight wq_b_s on"):
                self.measure()
        self.mono.build_activation_set.assert_not_called()

    def test_shared_activation_rejected_before_warmup(self):
        for key in ("win_kv", "h_out", "x_ffn", "gates_out", "scratch", "sync_ctr"):
            with self.subTest(key=key), mock.patch.object(self.acts[1][key], "ptr", self.acts[0][key].ptr):
                with self.assertRaisesRegex(ValueError, "independent activation"):
                    self.measure()
        self.shim.mono_launch_cluster.assert_not_called()

    def test_storage_change_stops_before_recapture(self):
        for key in ("kv_pool", "h_in", "scratch"):
            with self.subTest(key=key), mock.patch.object(self.mono, "_ColdGraph") as capture:
                leg = capture.return_value
                leg.time_block.return_value = (100, 100)
                leg.post_replay_clock.return_value = (2, 2.4)
                self.acts[1]["scratch"].zero_.side_effect = lambda: setattr(self.acts[1][key], "ptr", -1)
                with self.assertRaisesRegex(RuntimeError, "storage changed"):
                    self.measure()
                self.assertEqual(capture.call_count, 2)
                self.acts[1][key].ptr = id(self.acts[1][key])

    def test_invalid_samples_and_per_leg_wall_check(self):
        for timing, clock in (((0, 1), (2, 2)), ((1, float("nan")), (2, 2)), ((100, 120), (2, 2)),
                              ((1, 1), (float("inf"), 2)), ((1, 1), (0, 2))):
            a, b = mock.Mock(), mock.Mock()
            a.time_block.return_value, a.post_replay_clock.return_value = (100, 100), (2, 2)
            b.time_block.return_value, b.post_replay_clock.return_value = timing, clock
            self.mono._ColdGraph = mock.Mock(side_effect=[a, b, b, a])
            with self.subTest(timing=timing, clock=clock), self.assertRaises(RuntimeError):
                self.measure()

    def test_failed_proxy_stops_the_comparison(self):
        a, b = mock.Mock(), mock.Mock()
        self.mono._ColdGraph = mock.Mock(side_effect=[a, b])
        a.time_block.return_value = (100, 100)
        a.post_replay_clock.side_effect = RuntimeError("proxy failed")
        with self.assertRaisesRegex(RuntimeError, "proxy failed"):
            self.measure()
        a.time_block.assert_called_once_with(2)
        b.time_block.assert_not_called()
        for leg in (a, b):
            leg.graph.reset.assert_called_once_with()
        for act in self.acts:
            act["win_kv"].copy_.assert_not_called()

    def test_sticky_error_stops_before_capture(self):
        mono = self.mono
        self.acts[0]["sync_ctr"].tolist.return_value = [0] * 63 + [1]
        with self.assertRaisesRegex(RuntimeError, "rendezvous timed out"):
            self.measure()
        mono.torch.cuda.CUDAGraph.assert_not_called()


class PairCliTests(unittest.TestCase):
    def setUp(self):
        mono = self.mono = launcher()
        mono.tempfile = mock.MagicMock()
        mono.tempfile.TemporaryDirectory.return_value.__enter__.return_value = "."
        mono.build_shim_libs = mock.Mock()
        mono.build_shim_libs.return_value.mono_load_fn.return_value = 0
        mono.compile_mono_kernel = mock.Mock(side_effect=lambda repo, amdc, name, work: name + ".co")
        mono.verify_cluster_launch = mock.Mock()
        metrics = dict.fromkeys(("h_out", "x_ffn", "gates_out", "win_kv", "mla"), {"cos": 1., "rel_l2": 0.})
        mono.verify_bucket = mock.Mock(return_value=(True, metrics))
        mono.build_weight_set = mock.Mock(side_effect=lambda *a, **kw: {})
        mono.measure_bm128_pair = mock.Mock(return_value={})
        mono.measure_kloop_sol_us = mock.Mock(side_effect=AssertionError("unexpected SOL"))
        mono.measure_cudagraph_cold_us = mock.Mock(side_effect=AssertionError("unexpected single benchmark"))

    def cli(self, *flags):
        with mock.patch.object(sys, "argv", ["mono", *flags]), mock.patch("builtins.print") as output:
            self.mono.main()
        return [c.args[0] for c in output.call_args_list if c.args[0].startswith("JSON_PAIR:")]

    def test_reject_conflicts(self):
        for extra in (["--suffix", "_w8"], ["--compile-only"], ["--verify-only"], ["--cluster-check-only"],
                      ["--rotations", "17"], ["--min-sol-fraction", ".1"], ["--min-persist-fraction", ".1"],
                      ["--bm128-experiment", "route", "--aid-profile", "profile"], ["--aid-reverse"],
                      *(["--bm128-experiment", mode] for mode in self.mono.queue.PLACED)):
            with self.subTest(extra=extra), mock.patch.object(sys, "stderr"), self.assertRaises(SystemExit) as err:
                self.cli("--pair-bm128", "8", *extra)
            self.assertEqual(err.exception.code, 2)
        self.mono.build_shim_libs.assert_not_called()

    def test_pair_is_opt_in(self):
        self.assertEqual(self.cli("--verify-only", "--bm128-experiment", "s5"), [])
        self.assertEqual(self.mono.verify_bucket.call_count, 11)
        self.mono.measure_bm128_pair.assert_not_called()

    def test_stock_only(self):
        mono = self.mono
        self.assertEqual(self.cli("--pair-bm128", "8"), ["JSON_PAIR:{}"])
        self.assertEqual(mono.verify_bucket.call_count, 11)
        mono.measure_bm128_pair.assert_called_once()
        aa = mono.measure_bm128_pair.call_args
        self.assertIs(aa.args[1], aa.args[2])
        self.assertEqual(aa.kwargs["experiment"], mono.STOCK)

    def test_probe_parity_then_aa_ab(self):
        mono = self.mono
        self.assertEqual(self.cli("--pair-bm128", "2", "--bm128-experiment", "route"), ["JSON_PAIR:{}"] * 2)
        mono.verify_cluster_launch.assert_called_once_with(
            mono.build_shim_libs.return_value, mono.CLUSTER_PROBE + ".co", mono.torch.device.return_value
        )
        self.assertEqual(mono.verify_bucket.call_count, 12)
        aa, ab = mono.measure_bm128_pair.call_args_list
        self.assertIs(aa.args[1], aa.args[2])
        self.assertIs(aa.args[1], ab.args[1])
        self.assertIsNot(ab.args[1], ab.args[2])
        self.assertIs(aa.args[3], ab.args[3])
        self.assertEqual(len(ab.args[3]), 16)
        self.assertEqual(ab.args[5], 2)
        self.assertEqual(ab.kwargs["experiment"], mono.Experiment("route", (3, 0)))
        checks = [c for c in mono.verify_bucket.call_args_list if c.kwargs.get("seq_len") == 2]
        self.assertEqual([c.args[1] for c in checks], [ab.args[2], ab.args[1]])

    def test_no_timing_after_stock_parity_failure(self):
        mono = self.mono
        mono.verify_bucket.side_effect = [mono.verify_bucket.return_value] * 11 + [(False, {})]
        with self.assertRaisesRegex(SystemExit, "stock BM128"):
            self.cli("--pair-bm128", "1", "--bm128-experiment", "gl2")
        mono.measure_bm128_pair.assert_not_called()


if __name__ == "__main__":
    unittest.main()
