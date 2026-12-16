"""Host-only BM128 observer and page adapter contracts (no torch, HIP or AITER)."""

import hashlib
import importlib.util
import struct
import sys
import unittest
import weakref
from pathlib import Path
from typing import NamedTuple
from unittest import mock


path = Path(__file__).resolve().parents[2] / "tools/mi450/g1250_mono_calibrate.py"
spec = importlib.util.spec_from_file_location("mono_calibrate", path)
cal = importlib.util.module_from_spec(spec)
with mock.patch.dict(sys.modules, torch=None):
    spec.loader.exec_module(cal)

PAGE = cal.queue.PAGE
HOMES = [0] * 8 + [1] * 8


def records(homes):
    return [[1, c, 0x0F00F000 | w, (bit << 18) | w] for c, bit in enumerate(homes) for w in range(16)]


class EvidenceTests(unittest.TestCase):
    def test_coverage_and_residency(self):
        slots = records(HOMES)
        self.assertEqual(cal._decode(256, slots, [256, 0, 0]), HOMES)
        for status in ([255, 0, 0], [256, 1, 0], [256, 0, 1], [256, 0]):
            with self.subTest(status=status), self.assertRaises(RuntimeError):
                cal._decode(256, slots, status)
        for bad in (slots[:-1], slots + slots[:1], slots[:-1] + slots[:1]):
            with self.assertRaises(RuntimeError):
                cal._decode(256, bad, [256, 0, 0])
        for field, value in ((0, 0), (0, 2), (1, 16), (1, -1), (2, 0x0F00F000)):
            bad = records(HOMES)
            bad[-1][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(RuntimeError):
                cal._decode(256, bad, [256, 0, 0])
        slots[15][3] ^= 1 << 18
        with self.assertRaises(cal.CalibrationUnavailable):
            cal._decode(256, slots, [256, 0, 0])

    def test_shape_required_even_with_complete_coordinates(self):
        for homes in ([1], HOMES):
            slots = records(homes)
            slots[-1][2] ^= 1 << 12
            with self.assertRaisesRegex(RuntimeError, "invalid cluster shape=1"):
                cal._decode(len(slots), slots, [len(slots), 0, 0])

    def test_no_majority_or_cross_path_guess(self):
        good = [HOMES] * 4
        flipped = HOMES[::-1]
        for direct, replay, stable in ((good, [flipped] * 4, 0), (good, good[:3] + [flipped], 0),
                                       (good[:3] + [[1] + HOMES[1:]], good, 15)):
            with self.assertRaises(cal.CalibrationUnavailable) as failed:
                cal._assess(direct, replay)
            report = failed.exception.report
            self.assertEqual(report["stable_slots"], stable)
            self.assertEqual(report["replay"]["labels"], replay)
            self.assertNotIn("key", report)
        for row in ([0] * 16, [0] * 7 + [1, 0] + [1] * 7):
            with self.assertRaises(cal.CalibrationUnavailable) as failed:
                cal._assess([row] * 4, [row] * 4)
            self.assertIsNone(failed.exception.report["direct"]["fit"])
        for bad in (good[:3], good[:3] + [[False] + HOMES[1:]]):
            with self.assertRaises(cal.CalibrationUnavailable):
                cal._assess(good, bad)


class Device(NamedTuple):
    type: str
    index: int | None


class MockDeviceTests(unittest.TestCase):
    def setUp(self):
        self.device = Device("cuda", 1)
        torch = self.torch = mock.MagicMock(device=Device, Tensor=mock.Mock)
        self.cuda = torch.cuda
        self.cuda.current_device.return_value = 1
        self.cuda.is_current_stream_capturing.return_value = False
        self.stream = self.cuda.current_stream.return_value
        self.stream.cuda_stream = 123
        patch = mock.patch.dict(sys.modules, torch=torch)
        patch.start()
        self.addCleanup(patch.stop)


class ObserverTests(MockDeviceTests):
    def setUp(self):
        super().setUp()
        self.lib = mock.Mock()

        def lookup(out):
            out[0] = 1000 + self.lib.mono_observe_lookup.call_count
            return 0

        self.lib.mono_observe_lookup.side_effect = lookup
        self.lib.mono_observe.return_value = 0
        self.buffers = []
        for groups, homes in ((16, [1]), (256, HOMES)):
            for data, words in ((records(homes), groups * 4), ([groups, 0, 0], 3)):
                buf = mock.Mock()
                buf.numel.return_value = words
                buf.data_ptr.return_value = id(buf)
                buf.tolist.return_value = data
                self.buffers.append(buf)
        self.torch.empty.side_effect = self.buffers

    def test_smoke_then_checked_direct_and_replay(self):
        graph = self.cuda.CUDAGraph.return_value
        report = cal.observe(self.lib, self.device)
        self.assertEqual(report["key"], (3, 0))
        self.assertEqual(report["stable_slots"], 16)
        for name in ("direct", "replay"):
            self.assertEqual(report[name], dict(labels=[HOMES] * 4, stable_slots=16, fit=(3, 0)))
        self.assertEqual(self.lib.mono_observe_lookup.call_count, 2)
        calls = self.lib.mono_observe.call_args_list
        self.assertEqual(len(calls), 6)  # smoke, four direct and one capture
        for i, call in enumerate(calls):
            fn, stream, args, size, slot_words, status_words = call.args
            groups, slots, status = (16, *self.buffers[:2]) if i == 0 else (256, *self.buffers[2:])
            self.assertEqual((fn.value, stream), (1001 if i == 0 else 1002, 123))
            self.assertEqual((size, slot_words, status_words), (288, 4 * groups, 3))
            self.assertEqual(bytes(args), struct.pack("<QQI268x", id(slots), id(status), groups))
        self.cuda.graph.assert_called_once_with(graph, stream=self.stream)
        self.assertEqual(graph.replay.call_count, 4)
        graph.reset.assert_called_once_with()
        for buf, count in zip(self.buffers, (1, 1, 8, 8)):
            self.assertEqual(buf.tolist.call_count, count)
            self.assertEqual(buf.zero_.call_count, count + int(count == 8))  # plus before capture

    def test_lookup_failure_or_null_handle_stops_before_launch(self):
        self.lib.mono_observe_lookup.side_effect = [7, 0]
        for message in ("HIP lookup failed: 7", "null handle"):
            with self.assertRaisesRegex(RuntimeError, message):
                cal.observe(self.lib, self.device)
        self.lib.mono_observe.assert_not_called()
        self.torch.empty.assert_not_called()
        self.cuda.CUDAGraph.assert_not_called()

    def test_kernarg_alive_through_graph_reset(self):
        # A Mock's call history would itself keep the captured buffer alive.
        refs = []

        def launch(fn, stream, args, size, slot_words, status_words):
            if args.groups == 256:
                refs.append(weakref.ref(args))
            return 0

        def check_live():
            self.assertEqual(len(refs), 5)
            args = refs[-1]()
            self.assertIsNotNone(args)
            self.assertTrue(all(ref() is args for ref in refs))
            self.assertEqual((args.slots, args.status), tuple(map(id, self.buffers[2:])))

        self.lib.mono_observe = launch
        graph = self.cuda.CUDAGraph.return_value
        graph.replay.side_effect = graph.reset.side_effect = check_live
        cal.observe(self.lib, self.device)
        self.assertEqual(graph.replay.call_count, 4)
        graph.reset.assert_called_once_with()

    def test_default_stream_only_records_on_side_stream(self):
        self.cuda.default_stream.return_value = self.stream
        side = self.cuda.Stream.return_value
        side.cuda_stream = 456
        context = self.cuda.graph.return_value
        context.__enter__.side_effect = lambda: setattr(self.cuda.current_stream, "return_value", side)
        context.__exit__.side_effect = lambda *args: setattr(self.cuda.current_stream, "return_value", self.stream)
        graph = self.cuda.CUDAGraph.return_value
        graph.replay.side_effect = lambda: self.assertIs(self.cuda.current_stream(), self.stream)
        cal.observe(self.lib, self.device)
        self.cuda.graph.assert_called_once_with(graph, stream=side)
        self.assertEqual([c.args[1] for c in self.lib.mono_observe.call_args_list], [123] * 5 + [456])
        self.assertEqual(graph.replay.call_count, 4)

    def test_failures_stop_before_next_dispatch(self):
        self.buffers[1].tolist.return_value = [16, 0, 1]
        with self.assertRaisesRegex(RuntimeError, "timeout"):
            cal.observe(self.lib, self.device)
        self.lib.mono_observe.assert_called_once()
        self.cuda.CUDAGraph.assert_not_called()
        self.lib.mono_observe.return_value = 7
        with self.assertRaisesRegex(RuntimeError, "HIP launch failed: 7"):
            cal.observe(self.lib, self.device)
        self.buffers[2].tolist.assert_not_called()

    def test_missing_clusters_stop_first_replay(self):
        slots = records(HOMES)[:16] + [[0] * 4 for _ in range(240)]
        self.buffers[2].tolist.side_effect = [records(HOMES)] * 4 + [slots]
        self.buffers[3].tolist.side_effect = [[256, 0, 0]] * 4 + [[256, 240, 0]]
        with self.assertRaisesRegex(RuntimeError, r"\[256, 240, 0\]; 1-hit slots=16/256"):
            cal.observe(self.lib, self.device)
        self.cuda.CUDAGraph.return_value.replay.assert_called_once_with()
        self.cuda.CUDAGraph.return_value.reset.assert_called_once_with()

    def test_replay_timeout_is_not_a_skip(self):
        self.buffers[3].tolist.side_effect = [[256, 0, 0]] * 4 + [[256, 0, 1]]
        with self.assertRaises(RuntimeError):
            cal.observe(self.lib, self.device)
        self.cuda.CUDAGraph.return_value.replay.assert_called_once_with()

    def test_preconditions_before_allocation(self):
        for device in (Device("cuda", 0), Device("cuda", None), Device("cpu", 1), "cuda:1"):
            with self.assertRaises(ValueError):
                cal.observe_smoke(self.lib, device)
        for samples in (3, 4.0, True):
            with self.assertRaises(ValueError):
                cal.observe(self.lib, self.device, samples=samples)
        self.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaises(RuntimeError):
            cal.observe_smoke(self.lib, self.device)
        self.lib.mono_observe_lookup.assert_not_called()
        self.torch.empty.assert_not_called()


def queue_records(labels, v):
    tags = [((wave + 1) << 8) | v for wave in range(16)]
    return [row + tags for row in records(labels)]


def paired_labels(mask):
    # Independent inverse check via the existing rank/domain contract.
    return [cal.queue.task_cluster(c, 2, mask) >> 3 for c in range(16)]


class DynamicEvidenceTests(unittest.TestCase):
    def decode(self, slots):
        return cal._decode_dynamic(256, slots, [256, 0, 0])

    def test_all_queue_and_pipe_inputs(self):
        # Expected orientations by pipe and even/odd queue, not fitted to labels.
        masks = ((0x00, 0xff), (0x11, 0xee), (0x33, 0xcc), (0x77, 0x88))
        for v in range(64):
            with self.subTest(v=v):
                mask = masks[v // 16][v % 2]
                labels = paired_labels(mask)
                row = self.decode(queue_records(labels, v))
                self.assertEqual(row, dict(v=v, labels=labels, predicted_f=mask, observed_f=mask,
                                           wave_mismatches=0, wg_mismatches=0, decision="match", reason=None))

    def test_independent_observations_no_sign_or_rank_refit(self):
        for mask, wrong in ((0xff, 256), (0x10, 32)):
            labels = paired_labels(mask)
            row = self.decode(queue_records(labels, 0))
            self.assertEqual(row["labels"], labels)
            self.assertEqual((row["predicted_f"], row["observed_f"]), (0, mask))
            self.assertEqual((row["wg_mismatches"], row["wave_mismatches"]), (wrong, 16 * wrong))
            self.assertEqual((row["decision"], row["reason"]), ("counterexample", "prediction_mismatch"))
        for labels in (HOMES, [0] * 16):  # b=3 alone or unbalanced
            row = self.decode(queue_records(labels, 0))
            self.assertIsNone(row["observed_f"])
            self.assertEqual((row["decision"], row["reason"]), ("counterexample", "not_paired_b2"))

    def test_one_dissenting_wave_even_when_rotation_is_unchanged(self):
        for other, wrong in ((2, 0), (1, 1)):
            slots = queue_records(paired_labels(0), 0)
            slots[-1][-1] |= other
            row = self.decode(slots)
            self.assertIsNone(row["v"])
            self.assertIsNone(row["predicted_f"])
            self.assertEqual(row["v_histogram"], {"0": 4095, str(other): 1})
            self.assertEqual((row["wg_mismatches"], row["wave_mismatches"]), (wrong, wrong))
            self.assertEqual((row["decision"], row["reason"]), ("counterexample", "nonuniform_v"))

    def test_bad_tag_or_bad_observation_is_not_a_counterexample(self):
        for bad in (0, 63, 15 << 8, (16 << 8) | 64, -1, 4096.0):
            slots = queue_records(paired_labels(0), 0)
            slots[-1][-1] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "WG 255, wave 15"):
                self.decode(slots)
        slots = queue_records(paired_labels(0), 0)
        slots[-1][3] ^= 1 << 18
        with self.assertRaises(cal.CalibrationUnavailable):
            self.decode(slots)
        slots[-1][2] ^= 1 << 12
        with self.assertRaisesRegex(RuntimeError, "invalid cluster shape"):
            self.decode(slots)
        slots[-1].pop()
        with self.assertRaisesRegex(RuntimeError, "invalid queue observer record"):
            self.decode(slots)


class DynamicObserverTests(MockDeviceTests):
    def setUp(self):
        super().setUp()
        self.lib = mock.Mock()
        self.graph = self.cuda.CUDAGraph.return_value
        self.buffers = []

        def lookup(out):
            out[0] = 1001
            return 0

        def allocate(shape, *, dtype, device):
            index = len(self.buffers)
            groups = 16 if index < 2 else 256
            self.assertEqual((device, dtype), (self.device, self.torch.int32))
            self.assertEqual(shape, (3,) if index % 2 else (groups, 20))
            buf = mock.Mock()
            buf.data_ptr.return_value = id(buf)
            buf.numel.return_value = 3 if index % 2 else groups * 20
            labels = [1] if groups == 16 else paired_labels(0)
            buf.tolist.return_value = [groups, 0, 0] if index % 2 else queue_records(labels, 0)
            self.buffers.append(buf)
            return buf

        self.lib.mono_observe_lookup.side_effect = lookup
        self.lib.mono_observe.return_value = 0
        self.torch.empty.side_effect = allocate

    def test_counts_device_and_capture_checked_before_smoke(self):
        for name, values in (("samples", (True, 1.0, 0, -1, 17)), ("graph_nodes", (True, 16.0, 0, 2, 17))):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    cal.observe_dynamic(self.lib, self.device, **{name: value})
        for device in (Device("cuda", 0), Device("cuda", None), "cuda:1"):
            with self.assertRaises(ValueError):
                cal.observe_dynamic(self.lib, device)
        self.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaises(RuntimeError):
            cal.observe_dynamic(self.lib, self.device)
        self.lib.mono_observe_lookup.assert_not_called()
        self.torch.empty.assert_not_called()

    def test_missing_smoke_tag_stops_before_full_grid(self):
        def corrupt(*args):
            self.buffers[0].tolist.return_value[-1][-1] = 0
            return 0

        self.lib.mono_observe.side_effect = corrupt
        with self.assertRaisesRegex(RuntimeError, "invalid queue tag"):
            cal.observe_dynamic(self.lib, self.device)
        self.assertEqual(len(self.buffers), 2)
        self.lib.mono_observe.assert_called_once()
        self.cuda.CUDAGraph.assert_not_called()

    def test_default_single_node_is_not_a_static_profile(self):
        report = cal.observe_dynamic(self.lib, self.device)
        self.assertEqual(report["smoke"], dict(v=0, labels=[1]))
        self.assertEqual([r["sample"] for r in report["direct"]], list(range(8)))
        self.assertEqual([(r["replay"], r["node"]) for r in report["replay"]], [(i, 0) for i in range(8)])
        self.assertEqual(self.graph.replay.call_count, 8)
        self.assertEqual(set(report), {"smoke", "direct", "replay"})
        with self.assertRaises(cal.CalibrationUnavailable):
            cal.queue.fit_profile(report)

    def test_sixteen_live_nodes_reset_and_checked_in_order(self):
        refs, events = [], []
        context = self.cuda.graph.return_value
        context.__enter__.side_effect = lambda: events.append("capture")
        context.__exit__.side_effect = lambda *args: events.append("end")
        self.stream.synchronize.side_effect = lambda: events.append("sync")

        def launch(fn, stream, args, size, words, status_words):
            # Plain function: no Mock call history retaining the packed arguments.
            pos = len(refs)
            groups = 16 if pos == 0 else 256
            index = 0 if pos == 0 else 2 * max(1, pos - 2)  # two direct, then nodes 0..15
            slots, status = self.buffers[index:index + 2]
            self.assertEqual((fn.value, stream, size, words, status_words), (1001, 123, 288, groups * 20, 3))
            self.assertEqual(bytes(args), struct.pack("<QQII264x", id(slots), id(status), groups, 16))
            refs.append(weakref.ref(args))
            events.append(("launch", index))
            if pos == 1:
                for k, buf in enumerate(self.buffers[2:]):
                    buf.zero_.side_effect = lambda k=k: events.append(("zero", k))
                    buf.tolist.side_effect = lambda k=k: events.append(("read", k)) or mock.DEFAULT
            return 0

        def check_live():
            live = [ref() for ref in refs[3:]]
            self.assertNotIn(None, live)
            self.assertEqual(len(set(map(id, live))), 16)

        def replay():
            check_live()
            events.append("replay")
            for j, buf in enumerate(self.buffers[2::2]):
                v = (self.graph.replay.call_count - 1) * 16 + j
                # A coherent wrong prediction must not abort later nodes/replays.
                buf.tolist.return_value = queue_records(paired_labels(0), v)

        self.lib.mono_observe = launch
        self.graph.replay.side_effect = replay
        self.graph.reset.side_effect = check_live
        report = cal.observe_dynamic(self.lib, self.device, samples=2, graph_nodes=16)
        self.graph.reset.assert_called_once_with()
        self.assertEqual(len(self.buffers), 34)
        self.assertEqual([r["v"] for r in report["direct"]], [0, 0])
        self.assertEqual([(r["replay"], r["node"], r["v"]) for r in report["replay"]],
                         [(i // 16, i % 16, i) for i in range(32)])
        self.assertEqual(report["replay"][1]["decision"], "counterexample")
        capture = ["capture", *[("launch", 2 + 2*j) for j in range(16)], "end"]
        cycle = ([("zero", k) for k in range(32)] + ["replay", "sync"] + [("read", k) for k in range(32)])
        self.assertEqual(events[events.index("capture"):], capture + cycle * 2)

    def test_last_node_timeout_stops_before_next_replay(self):
        def timeout():
            self.buffers[-1].tolist.return_value = [256, 0, 1]

        self.graph.replay.side_effect = timeout
        with self.assertRaisesRegex(RuntimeError, "timeout"):
            cal.observe_dynamic(self.lib, self.device, samples=2, graph_nodes=16)
        self.graph.replay.assert_called_once_with()
        self.graph.reset.assert_called_once_with()


class ByteView:
    """Host stand-in for the launcher's flat uint8 allocation and its slices."""

    def __init__(self, ptr, nbytes, device, base=None):
        self.ptr, self.nbytes, self.device, self.base = ptr, nbytes, device, base

    def data_ptr(self):
        return self.ptr

    def numel(self):
        return self.nbytes

    def is_contiguous(self):
        return True

    def __getitem__(self, key):
        start, stop, _ = key.indices(self.nbytes)
        return ByteView(self.ptr + start, stop - start, self.device, self)


class CurrentPathTests(MockDeviceTests):
    def setUp(self):
        super().setUp()
        self.lib = mock.Mock()
        self.fixed = [1, 0, 0, 0, 0, 1, 1, 1] * 2  # b=2, F=0x11
        self.rows = [self.fixed] * 8
        self.before = cal._assess(self.rows, self.rows)
        self.observe = mock.Mock(return_value=self.before)
        self.live = []

        def allocate(size, *, dtype, device):
            self.assertIs(dtype, self.torch.uint8)
            raw = ByteView(len(self.live) * 64 * PAGE + 1, size, device)
            self.live.append(weakref.ref(raw))
            return raw

        self.torch.empty.side_effect = allocate
        self.probe = mock.Mock(side_effect=[self.read(3, 0), self.read(3, 0),
                                            self.read(17, 0xf0f0), self.read(17, 0xf0f0)])
        self.load = mock.Mock(return_value=self.probe)

    @staticmethod
    def read(pages, bits):
        return ([(bits >> i) & 1 for i in range(pages)], 0, [1.] * 8, 4)

    def check(self, **kwargs):
        with mock.patch.object(cal, "observe", self.observe), mock.patch.object(cal, "load_probe", self.load):
            return cal.check_current_path(self.lib, self.device, "probe.py", **kwargs)

    def test_equal_series_keep_both_stores_live(self):
        # Don't let Mock's call history keep the allocations alive.
        readings = []

        def probe(view):
            readings.append((view.data_ptr(), view.nbytes, view.device))
            pages = view.nbytes // PAGE
            return self.read(pages, 0 if pages == 3 else 0xf0f0)

        def observe(lib, device, *, samples):
            self.assertEqual(len(self.live), 0 if self.observe.call_count == 1 else 2)
            self.assertTrue(all(ref() is not None for ref in self.live))
            return cal._assess(self.rows[:samples], self.rows[:samples])

        self.observe.side_effect = observe
        self.load.return_value = probe
        report = self.check(samples=5)
        self.assertEqual(set(report), {"before", "after"})
        self.assertEqual(report["before"], report["after"])
        self.assertEqual(self.observe.call_args_list, [mock.call(self.lib, self.device, samples=5)] * 2)
        self.load.assert_called_once_with("probe.py")
        self.assertEqual(readings, [(41 * PAGE, 3 * PAGE, self.device)] * 2
                         + [(65 * PAGE, 17 * PAGE, self.device)] * 2)

    def test_invalid_digest_stops_before_observation(self):
        with mock.patch.object(cal, "observe", self.observe), mock.patch.object(Path, "read_bytes", return_value=b"bad"), \
                self.assertRaisesRegex(cal.CalibrationUnavailable, "SHA256") as failed:
            cal.check_current_path(self.lib, self.device, "probe.py")
        self.assertEqual(failed.exception.report, {})
        self.observe.assert_not_called()
        self.torch.empty.assert_not_called()

    def test_incomplete_before_stops_before_allocation(self):
        self.observe.return_value = cal._assess(self.rows, self.rows[:-1])
        with self.assertRaises(cal.CalibrationUnavailable):
            self.check()
        self.observe.assert_called_once_with(self.lib, self.device, samples=8)
        self.torch.empty.assert_not_called()

    def test_changed_repeat_window_rejected_before_second_read(self):
        getitem = ByteView.__getitem__

        def changed(data, key):
            view = getitem(data, key)
            if self.probe.called:
                setattr(view, field, value)
            return view

        for field, value in (("ptr", 42 * PAGE), ("nbytes", 2 * PAGE), ("device", Device("cuda", 0))):
            self.probe.side_effect = [self.read(3, 0)]
            with self.subTest(field=field), mock.patch.object(ByteView, "__getitem__", changed), \
                    self.assertRaisesRegex(cal.CalibrationUnavailable, "window") as failed:
                self.check()
            self.assertEqual(failed.exception.report, {"before": self.before})
            self.probe.assert_called_once()
            self.probe.reset_mock()

    def test_store_bits_must_match_first_read(self):
        phase = mock.Mock()
        phase.tolist.side_effect = [[0, 0, 0], [0, 0, 1]]  # wrapper vs launcher packing
        self.probe.side_effect = [(phase, 0, [1.] * 8, 4)]
        with self.assertRaisesRegex(cal.CalibrationUnavailable, "initial 3-page phases"):
            self.check()
        self.probe.assert_called_once()

    def test_changed_last_page_stops_immediately(self):
        scratch = self.read(3, 0)
        for pages, reads in ((3, [scratch, self.read(3, 4)]),
                             (17, [scratch, scratch, self.read(17, 0xf0f0), self.read(17, 0x1f0f0)])):
            self.probe.side_effect = reads
            with self.subTest(pages=pages), self.assertRaisesRegex(cal.CalibrationUnavailable, f"{pages}-page"):
                self.check()
            self.observe.assert_called_once()
            self.assertEqual(self.torch.empty.call_count, len(reads) // 2)
            self.assertEqual(self.probe.call_count, len(reads))
            for callback in (self.observe, self.torch.empty, self.probe):
                callback.reset_mock()

    def test_both_readings_require_trusted_phases(self):
        weak = ([0, 0, 0], 1, [1.] * 8, 4)
        for reads in ([weak], [self.read(3, 0), weak]):
            self.probe.side_effect = reads
            with self.subTest(count=len(reads)), self.assertRaisesRegex(cal.CalibrationUnavailable, "weak") as failed:
                self.check()
            self.assertEqual(failed.exception.report, {"before": self.before})
            self.assertEqual(self.probe.call_count, len(reads))
            self.probe.reset_mock()

    def test_launcher_unavailable_bridges_distinct_queue_classes(self):
        self.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(cal.CalibrationUnavailable, "during capture") as failed:
            self.check()
        cause = failed.exception.__cause__
        self.assertEqual(type(cause).__name__, "CalibrationUnavailable")
        self.assertIsNot(type(cause), cal.CalibrationUnavailable)
        self.assertEqual(str(cause), str(failed.exception))
        self.assertEqual(failed.exception.report, {"before": self.before})
        self.probe.assert_not_called()

    def test_probe_faults_propagate_unchanged(self):
        for error in (ValueError("bad argument"), RuntimeError("HIP fault")):
            self.probe.side_effect = error
            with self.subTest(error=error), self.assertRaises(type(error)) as failed:
                self.check()
            self.assertIs(failed.exception, error)

    def test_different_but_separately_stable_keys(self):
        after = cal._assess([HOMES] * 8, [HOMES] * 8)
        self.observe.side_effect = [self.before, after]
        with self.assertRaisesRegex(cal.CalibrationUnavailable, "key changed") as failed:
            self.check()
        self.assertEqual(failed.exception.report, {"before": self.before, "after": after})

    def test_recorded_replay_drift_preserves_comparison(self):
        ff = [1, 1, 1, 1, 0, 0, 0, 0] * 2
        f33 = [1, 1, 0, 0, 0, 0, 1, 1] * 2
        replay = [self.fixed, ff, *self.rows[:4], f33, f33]
        with self.assertRaises(cal.CalibrationUnavailable) as unstable:
            cal._assess(self.rows, replay)
        self.observe.side_effect = [self.before, unstable.exception]
        with self.assertRaises(cal.CalibrationUnavailable) as failed:
            self.check()
        report = failed.exception.report
        self.assertEqual(report["before"]["key"], (2, 0x11))
        self.assertEqual(report["after"]["stable_slots"], 4)
        self.assertNotIn("key", report["after"])
        fixed = report["before"]["direct"]["labels"][0]
        mismatches = [sum(a != b for a, b in zip(fixed, row, strict=True))
                      for row in report["after"]["replay"]["labels"]]
        self.assertEqual(mismatches, [0, 12, 0, 0, 0, 0, 4, 4])

    def test_observer_fault_propagates(self):
        self.observe.side_effect = [self.before, RuntimeError("timeout")]
        with self.assertRaisesRegex(RuntimeError, "timeout"):
            self.check()
        self.assertEqual(self.observe.call_count, 2)


class ProbeTests(MockDeviceTests):
    def setUp(self):
        super().setUp()
        self.window = mock.Mock(device=self.device, dtype=self.torch.uint8, ndim=1)
        self.window.is_contiguous.return_value = True
        self.window.numel.return_value = 3 * PAGE
        self.window.data_ptr.return_value = PAGE

    def test_pinned_source_only(self):
        with mock.patch.object(Path, "read_bytes", return_value=b"raise AssertionError"), \
                self.assertRaisesRegex(cal.CalibrationUnavailable, "SHA256"):
            cal.load_probe("probe.py")
        source = b"assert __package__ == 'aiter.ops.flydsl.kernels'\ndef probe_phase(tensor, npass=4): pass\n"
        with mock.patch.object(Path, "read_bytes", return_value=source) as read, \
                mock.patch.object(cal, "_PROBE_SHA256", hashlib.sha256(source).hexdigest()), \
                mock.patch.dict(cal.linecache.cache):
            callback = cal.load_probe("probe.py")
            filename = str(Path("probe.py").resolve())
            self.assertEqual(callback._probe.__globals__["__file__"], filename)
            self.assertEqual(callback._probe.__code__.co_filename, filename)
            self.assertEqual("".join(cal.linecache.getlines(filename)), source.decode())
            read.assert_called_once_with()

    def test_fresh_polarity_for_every_page_and_cold_sweep(self):
        events = []
        self.torch.empty.return_value.sum.side_effect = lambda: events.append("read")
        self.cuda.synchronize.side_effect = lambda device: events.append("sync")

        def probe(tensor, npass):
            self.assertEqual(npass, 4)
            self.assertFalse(hasattr(probe, "label_xor"))
            events.append("probe")
            probe.label_xor = polarity
            return raw, 0, [0.9] * 8, 4

        callback = cal._PageProbe(probe)
        for pages, polarity in ((3, 0), (17, 1)):
            probe.label_xor = 1 - polarity
            raw = [p % 2 for p in range(pages)]
            self.window.numel.return_value = pages * PAGE
            result = callback(self.window)
            self.assertEqual(result, ([x ^ polarity for x in raw], 0, [0.9] * 8, 4))
            self.assertEqual(callback.evidence[-1]["raw"], raw)
            self.assertEqual(callback.evidence[-1]["label_xor"], polarity)
        self.assertEqual(events, ["read", "sync", "probe", "sync"] * 2)
        self.assertEqual(self.torch.empty.call_args_list,
                         [mock.call(1 << 28, dtype=self.torch.int32, device=self.device)] * 2)

    def test_stale_or_untrusted_no_retry(self):
        good = ([1, 0, 1], 0, [1.] * 8, 4)
        for label, result in ((None, good), (True, good), (1., good), (2, good), (0, None),
                              (0, ([0, 1], *good[1:])), (0, ([0, 2, 0], *good[1:])),
                              (1, (good[0], 1, *good[2:])), (1, (good[0], 0, [0.89] * 8, 4))):
            def source(tensor, npass):
                if label is not None:
                    probe.label_xor = label
                return result

            probe = mock.Mock(side_effect=source)
            probe.label_xor = 1
            callback = cal._PageProbe(probe)
            with self.subTest(label=label, result=result), self.assertRaises(cal.CalibrationUnavailable):
                callback(self.window)
            probe.assert_called_once_with(self.window, npass=4)
            self.assertFalse(callback.evidence)
        probe = mock.Mock(side_effect=RuntimeError("HIP fault"))
        with self.assertRaisesRegex(RuntimeError, "HIP fault"):
            cal._PageProbe(probe)(self.window)
        probe.assert_called_once()

    def test_window_guards_before_sweep(self):
        probe = mock.Mock()
        callback = cal._PageProbe(probe)
        for field, value in (("device", Device("cuda", 0)), ("dtype", self.torch.int32), ("ndim", 2),
                             ("is_contiguous", lambda: False), ("numel", lambda: 0), ("numel", lambda: PAGE + 1),
                             ("data_ptr", lambda: 0), ("data_ptr", lambda: PAGE + 1)):
            with self.subTest(field=field), mock.patch.object(self.window, field, value), self.assertRaises(ValueError):
                callback(self.window)
        self.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaises(RuntimeError):
            callback(self.window)
        probe.assert_not_called()
        self.torch.empty.assert_not_called()


if __name__ == "__main__":
    unittest.main()
