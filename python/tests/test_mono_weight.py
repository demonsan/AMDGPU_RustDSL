"""Host-only single-projection experiments: real probing, packing and crossover contracts."""

import importlib.util
import json
import struct
import sys
import unittest
from collections import namedtuple
from math import prod
from pathlib import Path
from unittest import mock


TOOLS = Path(__file__).resolve().parents[2] / "tools/mi450"
Device = namedtuple("Device", "type index")
DEVICE = Device("cuda", 0)


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


with mock.patch.dict(sys.modules, torch=mock.MagicMock(device=Device)):
    m = load("g1250_fam_attn_mono")
    cal = load("g1250_mono_calibrate")
    dy = load("g1250_mono_dynamic")
    weight = load("g1250_mono_weight")
PAGE = m.queue.PAGE
ROUTE = m.kernel_symbol(128, mode="route_hw")
WOA = m.kernel_symbol(128, mode="woa_w_hw")
Projection = namedtuple("Projection", "w sw slot pages w_shape sw_shape")
CASES = {
    "woa": Projection("wo_a_w", "wo_a_s", 21, 17, (8, 64, 256, 16, 16), (8, 32, 128)),
    "wqb": Projection("wq_b_w", "wq_b_s", 11, 21, (2048, 80, 16, 16), (1024, 40)),
    "wob": Projection("wo_b_w", "wo_b_s", 23, 21, (320, 512, 16, 16), (160, 256)),
}


def observation():
    def row(**index):
        return dict(index, v=0, labels=[cal._predicted_bit(0, c) for c in range(16)],
                    predicted_f=0, observed_f=0, decision="match", reason=None, wave_mismatches=0, wg_mismatches=0)

    return dict(smoke=dict(v=0, labels=[0]), direct=[row(sample=i) for i in range(4)],
                replay=[row(replay=i // 16, node=i % 16) for i in range(64)])


class Buffer:
    """Symbolic bytes: track source identity and the scatter used to write each view."""
    device = DEVICE
    dtype = m.torch.uint8
    scatter = None

    def __init__(self, ptr=None, size=256, shape=()):
        self.ptr = id(self) if ptr is None else ptr
        self.nbytes, self.shape, self.payload = size, shape, id(self)

    def data_ptr(self):
        return self.ptr

    def numel(self):
        return self.nbytes

    def is_contiguous(self):
        return True

    def __getitem__(self, s):
        return Buffer(self.ptr + s.start, s.stop - s.start)

    def view(self, *shape):
        return self

    def view_as(self, src):
        self.shape = src.shape
        return self

    def copy_(self, src):
        self.payload = src.payload

    def index_copy_(self, dim, index, src):
        if dim != 0 or self.nbytes != src.nbytes:
            raise ValueError("wrong scatter extent")
        self.scatter = index
        self.copy_(src)

    def index_select(self, dim, index):
        return self if index == self.scatter else Buffer()

    def zero_(self):
        self.payload = 0


def original_weights():
    wt = {k: Buffer() for k in m.LAUNCH_WEIGHT_KEYS}
    for case in CASES.values():
        for key, shape in ((case.w, case.w_shape), (case.sw, case.sw_shape)):
            wt[key] = Buffer(size=prod(shape), shape=shape)
    return wt


def activation(*args):
    keys = ("h_in sub_prev pre_mix post_mix comb_mix cos_sin positions kv_pool kv_idx_p win_kv_init win_kv "
            "kv_idx_w swa_slots h_out x_ffn gates_out sync_ctr")
    return dict({k: Buffer() for k in keys.split()}, scratch=Buffer(size=90 << 20), _hw=True,
                m_rows=128, kv_rows=4096, win_rows=512, max_pos=1024, sm_scale=.1)


class Blocks:
    """One mutable tag per 2 KiB W or 4 B SW subblock; slices share tags for copy_."""
    def __init__(self, cells, width, shape=()):
        self.cells, self.width, self.shape = cells, width, shape

    def view(self, *shape):
        if isinstance(shape[0], tuple):
            shape, = shape
        size = len(self.cells) * self.width
        if shape[0] == -1:
            shape = (size // prod(shape[1:]), *shape[1:])
        if prod(shape) != size:
            raise ValueError("subblock count changed")
        return Blocks(self.cells, self.width, shape)

    reshape = view

    def rows(self, axis):
        step = prod(self.shape[axis:]) // self.width
        return [self.cells[i:i + step] for i in range(0, len(self.cells), step)]

    def __getitem__(self, key):
        axis = len(key) - 1
        start, stop, step = key[-1].indices(self.shape[axis])
        assert key[:-1] == (slice(None),) * axis and step == 1
        stride = prod(self.shape[axis + 1:])
        lo, hi = start * stride, stop * stride
        assert lo % self.width == hi % self.width == 0
        shape = (*self.shape[:axis], stop - start, *self.shape[axis + 1:])
        cells = [v for row in self.rows(axis) for v in row[lo // self.width:hi // self.width]]
        return Blocks(cells, self.width, shape)

    def transpose(self, a, b):
        assert (a, b) == (0, 1)
        rows = self.rows(2)
        return Blocks([v for j in range(self.shape[1]) for row in rows[j::self.shape[1]] for v in row], self.width)

    @staticmethod
    def cat(parts, dim):
        rows = zip(*(part.rows(dim) for part in parts), strict=True)
        return Blocks([v for group in rows for row in group for v in row], parts[0].width)

    def new_zeros(self, shape):
        return Blocks([[0] for _ in range(prod(shape) // self.width)], self.width, shape)

    def copy_(self, src):
        for dst, tag in zip(self.cells, src.cells, strict=True):
            dst[:] = tag


class UnitTests(unittest.TestCase):
    def test_domain_units_inverse_and_padding(self):
        def nonzero(padding):
            return mock.Mock(item=lambda: sum(tag != [0] for tag in padding.cells))

        for name in ("wqb", "wob"):
            case = CASES[name]
            w = Blocks([[i + 1] for i in range(20480)], 2048, case.w_shape)
            sw = Blocks([[i + 1] for i in range(10240)], 4, case.sw_shape)
            with self.subTest(projection=name), mock.patch.object(m.torch, "cat", side_effect=Blocks.cat), \
                    mock.patch.object(m.torch, "count_nonzero", side_effect=nonzero):
                units, scales = m._b_weight_units(name, w, sw)
                self.assertEqual((units.shape, scales.shape), ((2560, 16384), (4, 16384)))
                # Check domain order independently: a matching but wrong inverse would also round-trip.
                expected_w, expected_sw = [0] * 20480, [0] * 16384
                k_blocks = 10 if name == "wqb" else 64
                for i in range(len(expected_w)):
                    n, k = divmod(i, k_blocks)
                    if name == "wqb":
                        d, j = divmod(n, 1024)
                        # Eight head blocks, then four adjacent two-block tails per granule.
                        offset = j * 8 + k if k < 8 else 8192 + j * 2 + k - 8
                        scale = (j // 2) * 16 + k
                    else:
                        d, kl = divmod(k, 32)
                        offset = n * 32 + kl
                        scale = (n // 2) * 32 + kl
                    expected_w[d * 10240 + offset] = i + 1
                    expected_sw[d * 8192 + scale] = (n // 2) * k_blocks + k + 1
                self.assertEqual([v[0] for v in units.cells], expected_w)
                self.assertEqual([v[0] for v in scales.cells], expected_sw)
                restored = m._inverse_b_weight_units(name, units, scales)
                for got, src in zip(restored, (w, sw), strict=True):
                    self.assertEqual((got.shape, got.cells), (src.shape, src.cells))
                scales.cells[-1][0] = 1
                with self.assertRaisesRegex(RuntimeError, "scale padding"):
                    m._inverse_b_weight_units(name, units, scales)


class WeightTests(unittest.TestCase):
    def setUp(self):
        def patch(obj, name, **kwargs):
            p = mock.patch.object(obj, name, **kwargs)
            self.addCleanup(p.stop)
            return p.start()

        self.handles = {m.kernel_symbol(bm): bm for bm in m.VALID_BMS}
        self.handles.update({ROUTE: 129, WOA: 130})
        m.torch.Tensor = Buffer
        self.cuda = m.torch.cuda
        self.cuda.current_device.return_value = 0
        self.cuda.current_stream.return_value = object()
        self.cuda.is_current_stream_capturing.return_value = False
        self.originals = []
        self.windows = []

        def allocate(size, **kw):
            stride = (size + PAGE - 1) // PAGE
            return Buffer((1000 + stride * len(self.windows)) * PAGE + 7, size)

        def read(window):
            if not self.windows or self.windows[-1] is not window:
                self.windows.append(window)
            pages = window.nbytes // PAGE
            bits = len(self.windows) | (1 << (pages - 1))
            phase = [(bits >> i) & 1 for i in range(pages)]
            self.probe.evidence.append(dict(phase=phase.copy(), label_xor=1, weak=0, agree=[1.] * 8))
            return phase, 0, [1.] * 8, 4

        def build(device, seed, include_dq):
            self.assertEqual(self.verify.call_count, 19)
            wt = original_weights()
            self.originals.append((wt, wt.copy()))
            return wt

        def capture(*args, act, **kwargs):
            self.assertIs(act["_hw"], True)
            history = (0x487, (1, 16)) if self.capture.call_count % 2 else (0x585, (32, 48))
            leg = mock.Mock(act=act, timed_hw=history)
            leg.time_block.return_value = (10., 10.)
            leg.post_replay_clock.return_value = (1., 2.)
            return leg

        self.probe = mock.Mock(evidence=[], side_effect=read)
        self.loader = patch(cal, "load_probe", return_value=self.probe)
        self.observe = patch(cal, "observe_dynamic", side_effect=lambda *a, **kw: observation())
        self.empty = patch(m.torch, "empty", side_effect=allocate)
        self.equal = patch(m.torch, "equal", side_effect=lambda a, b: (a.payload, a.nbytes, a.shape) ==
                           (b.payload, b.nbytes, b.shape))
        patch(m, "granule_index", side_effect=lambda kind, bits, device: (kind, bits))
        self.verify = patch(m, "verify_bucket", return_value=(True, {"cos": 1.}))
        self.build = patch(m, "build_weight_set", side_effect=build)
        patch(m, "_cold_activation_set", side_effect=activation)
        self.capture = patch(m, "_ColdGraph", side_effect=capture)

    def select(self, projection):
        symbol = m.kernel_symbol(128, mode=projection + "_w_hw")
        self.handles[symbol] = self.handles.pop(WOA)
        return symbol

    def invoke(self, **kwargs):
        return weight.run_weight_only("shim", self.handles, DEVICE, "observer", "probe", **kwargs)

    def test_verify_only_reuses_one_double_read_store(self):
        result = self.invoke(verify_only=True)
        json.dumps(result, allow_nan=False)
        self.loader.assert_called_once_with("probe")
        self.assertEqual(self.observe.call_args_list, [mock.call("observer", DEVICE, samples=4, graph_nodes=16)] * 4)
        self.assertEqual(list(result["observations"]), ["before_probes", "after_probes", "after_verification", "end"])
        self.assertGreaterEqual(result["probe_s"], 0)
        self.assertEqual(result["weights"], {"X": [self.probe.evidence]})
        self.assertEqual(self.probe.call_args_list, [mock.call(self.windows[0])] * 2)
        self.assertNotIn("comparisons", result)
        self.build.assert_not_called()
        self.capture.assert_not_called()
        self.check_verification("woa", None)

    def check_verification(self, projection, seq):
        pages = CASES[projection].pages
        calls = self.verify.call_args_list
        self.assertEqual(len(calls), 19)
        self.assertEqual([c.args[1:4] for c in calls[:7]], [(16, 16, 16), (48, 48, 36), (80, 80, 72),
                         (96, 96, 96), (48, 48, 35), (128, 128, 128), (129, 128, 128)])
        self.assertTrue(calls[4].kwargs["adversarial"])
        for call in calls[5:7]:
            self.assertEqual(call.kwargs["seq_len"], seq)
        self.assertEqual(calls[6].kwargs["experiment"], m.Experiment("route_hw"))
        store, = calls[7].kwargs["experiment"].weights
        self.assertEqual((store.data.ptr, store.data.nbytes, store.bits),
                         (self.windows[0].ptr, pages * PAGE, (1 << (pages - 1)) | 1))
        for i, batch in enumerate((calls[7:13], calls[13:])):
            self.assertEqual([(c.args[3], c.kwargs["seq_len"]) for c in batch],
                             [(128, None), (128, 4), (128, 2), (128, 1), (97, 6), (96, 6)])
            for call in batch:
                exp = call.kwargs["experiment"]
                self.assertEqual((call.args[1:3], exp.mode, exp.scratch), ((130, 128), projection + "_w_hw", None))
                self.assertEqual(len(exp.weights), 1)
                self.assertIs(exp.weights[0], store)
                self.assertIs(exp.reverse, bool(i))

    def test_real_cross_binds_each_rotation_to_its_endpoint(self):
        self.check_cross("woa")

    def test_wqb_cross(self):
        self.check_cross("wqb")

    def test_wob_cross(self):
        self.check_cross("wob")

    def check_cross(self, projection):
        symbol = self.select(projection)
        case = CASES[projection]
        marker = f"_{projection}_weight_map"
        woa = projection == "woa"
        mask = 0x1FFFF if woa else 0x1FFFFF
        w_size = (case.pages - 1) * PAGE

        # Only abstract the B tensor transforms here; exercise their layouts separately.
        def units(name, w, sw):
            self.assertEqual((name, w.shape, sw.shape), (projection, case.w_shape, case.sw_shape))
            padded = Buffer(size=65536)
            padded.copy_(sw)
            return w, padded

        def inverse(name, w, sw):
            self.assertEqual((name, w.nbytes, sw.nbytes), (projection, 20 * PAGE, 65536))
            linear = Buffer(size=40960, shape=case.sw_shape)
            linear.copy_(sw)
            return w, linear

        with mock.patch.object(m, "_b_weight_units", side_effect=units) as pack, \
                mock.patch.object(m, "_inverse_b_weight_units", side_effect=inverse) as unpack:
            result = self.invoke(seq_len=2, projection=projection)
        self.assertEqual(pack.call_count, 0 if woa else 6 * 16)
        self.assertEqual(unpack.call_count, pack.call_count)
        encoded = json.dumps(result, allow_nan=False)
        self.assertEqual(result["projection"], projection)
        self.check_verification(projection, 2)
        self.assertEqual(self.build.call_args_list, [mock.call(DEVICE, seed=1000 + i, include_dq=False) for i in range(16)])
        self.assertEqual(self.probe.call_count, 64)
        self.assertEqual(len(self.windows), 32)
        for i, window in enumerate(self.windows):
            self.assertEqual((window.ptr % PAGE, window.nbytes), (0, case.pages * PAGE))
            self.assertEqual(self.empty.call_args_list[i].args, ((case.pages + 1) * PAGE - 1,))
            self.assertNotIn(str(window.ptr), encoded)
            self.assertEqual(self.probe.call_args_list[2 * i:2 * i + 2], [mock.call(window)] * 2)
            self.assertEqual(result["weights"]["XY"[i // 16]][i % 16], self.probe.evidence[2 * i:2 * i + 2])
        self.assertEqual(self.equal.call_count, 12 * 16 * 2)
        self.assertEqual(self.capture.call_count, 12)
        reports = result["comparisons"]
        self.assertEqual(list(reports), ["route_aa", "route_vs_local", "local_vs_remote"])
        for j, (a, b) in enumerate((("route", "route"), ("route", "local"), ("local", "remote"))):
            report = list(reports.values())[j]
            self.assertEqual(report["roles"], dict(A=a, B=b))
            self.assertEqual((report["n_pairs"], report["n_replays"], report["rotations"]), (16, 6, 16))
            self.assertEqual([p["labels"] for p in report["preparation"]], ["AB", "BA"])
            for phase in report["preparation"]:
                self.assertGreaterEqual(min(phase["X_s"], phase["Y_s"]), 0)
            for label, role in (("A", a), ("B", b)):
                self.assertEqual(report[label]["kernel"], ROUTE if role == "route" else symbol)
                self.assertIs(report[label]["reverse"], role == "remote")
                for i, pair in enumerate(report["pairs"]):
                    x = (label == "A") == (i < 8)
                    sample = pair[label]
                    self.assertEqual((sample["endpoint"], sample["hw_last_timed_tag"], sample["hw_cumulative_seen_keys"]),
                                     ("X", 0x487, (1, 16)) if x else ("Y", 0x585, (32, 48)))
            calls = self.capture.call_args_list[4 * j:4 * j + 4]
            for k, role in enumerate((a, b, b, a)):
                call = calls[k]
                exp, act = call.kwargs["experiment"], call.kwargs["act"]
                self.assertIs(act, calls[k % 2].kwargs["act"])
                self.assertIsNone(exp.scratch)
                self.assertIs(exp.reverse, role == "remote")
                linear = role == "route"
                self.assertEqual(call.args[1], self.handles[ROUTE if linear else symbol])
                self.assertEqual(exp.mode, "route_hw" if linear else projection + "_w_hw")
                self.assertEqual(len(call.args[4]), 16)
                self.assertEqual(len(exp.weights), 0 if linear else 16)
                for i, wt in enumerate(call.args[4]):
                    index = 16 * (k % 2) + i
                    base = self.windows[index].ptr
                    bits = (1 << (case.pages - 1)) | (1 + index)
                    control = 0 if linear else bits ^ (mask if exp.reverse else 0)
                    orig, before = self.originals[i]
                    self.assertEqual(orig, before)
                    buf = m.pack_mono_kernarg(act, wt, 128, experiment=exp)
                    original = m.pack_mono_kernarg(act, orig, 128, experiment=m.Experiment("route_hw"))
                    expected = bytearray(original)
                    struct.pack_into("<QQ", expected, case.slot * 8, base, base + w_size)
                    struct.pack_into("<I", expected, 284, control)
                    self.assertEqual(buf, expected)  # No stale slots, including other projections.
                    sw_size = 32768 if woa else (40960 if linear else 65536)
                    self.assertEqual((wt[case.w].nbytes, wt[case.sw].nbytes), (w_size, sw_size))
                    self.assertEqual(set(wt) - set(orig), set() if linear else {"_aid_weights", marker})
                    if linear:
                        self.assertEqual(exp, m.Experiment("route_hw"))
                    else:
                        self.assertEqual(wt[marker], control)
                        self.assertIs(wt["_aid_weights"], exp.weights[i])
                        self.assertEqual((exp.weights[i].data.ptr, exp.weights[i].bits), (base, bits))
                    for key, src in before.items():
                        self.assertEqual(src.payload, id(src))
                        self.assertEqual(wt[key].payload, src.payload)
                        if key not in (case.w, case.sw):
                            self.assertIs(wt[key], src)
                    for key, kind in ((case.w, "W"), (case.sw, "SW")):
                        self.assertEqual(wt[key].scatter, None if linear else (kind if woa else "B_" + kind, control))

    def test_reject_handles_capture_and_changed_stream(self):
        for key in tuple(self.handles):
            with mock.patch.dict(self.handles), self.assertRaises(ValueError):
                del self.handles[key]
                self.invoke()
        with mock.patch.dict(self.handles, {WOA: self.handles[ROUTE]}), self.assertRaises(ValueError):
            self.invoke()
        with mock.patch.object(self.cuda, "current_device", return_value=1), self.assertRaises(ValueError):
            self.invoke()
        with mock.patch.object(self.cuda, "is_current_stream_capturing", return_value=True), self.assertRaises(RuntimeError):
            self.invoke()
        with mock.patch.object(self.cuda, "current_stream", side_effect=[1, 2]), self.assertRaises(RuntimeError):
            self.invoke()
        self.observe.assert_not_called()

    def test_projection_and_handle_mismatch_precedes_probes(self):
        for projection in ("wqb", "wob", "wq_b", "WOB", "wqb_w_hw", None):
            with self.assertRaises(ValueError):
                self.invoke(projection=projection)
        self.select("wqb")
        with self.assertRaises(ValueError):
            self.invoke(projection="wob")
        with mock.patch.dict(self.handles, {WOA: 131}), self.assertRaises(ValueError):
            self.invoke(projection="wqb")
        self.observe.assert_not_called()

    def test_b_bank_guard_includes_unused_final_page(self):
        self.select("wqb")
        self.empty.side_effect = [Buffer(PAGE, 22 * PAGE), Buffer(21 * PAGE, 22 * PAGE)]
        with self.assertRaisesRegex(cal.CalibrationUnavailable, "overlapping"):
            self.invoke(projection="wqb")
        self.verify.assert_not_called()

    def test_b_last_bank_guard_covers_originals_before_any_copy(self):
        self.select("wob")
        build = self.build.side_effect

        def overlap(*args, **kwargs):
            wt = build(*args, **kwargs)
            if self.build.call_count == 16:
                wt["wq_b_s"].ptr = self.windows[-1].ptr + 21 * PAGE - 1
            return wt

        self.build.side_effect = overlap
        with self.assertRaisesRegex(ValueError, "overlaps original"):
            self.invoke(projection="wob")
        self.equal.assert_not_called()
        self.capture.assert_not_called()

    def test_b_rejects_short_probe_and_scratch_extension(self):
        for pages, scratch in ((21, True), (20, False), (22, False), (21., False)):
            with self.assertRaises(ValueError):
                m.probe_store(DEVICE, self.probe, scratch=scratch, weight_pages=pages)
        self.empty.assert_not_called()
        self.select("wob")
        self.probe.side_effect = lambda window: ([0] * 17, 0, [1.] * 8, 4)
        with self.assertRaisesRegex(m.queue.CalibrationUnavailable, "21 page phase bits"):
            self.invoke(projection="wob", verify_only=True)
        self.verify.assert_not_called()

    def test_b_source_shape_and_storage_guards(self):
        wt = original_weights()
        store = m.PageStore(Buffer(64 * PAGE, 21 * PAGE), 1 << 20)
        for name, other in (("wqb", "wob"), ("wob", "wqb")):
            case = CASES[name]
            exp = m.Experiment(name + "_w_hw", weights=(store,))
            with self.assertRaises(ValueError):
                m.place_weights(wt, store, projection=name)  # No implicit legacy AID scatter.
            with self.assertRaises(ValueError):
                weight._pack(wt, store, exp, DEVICE, projection=other)
            for key, wrong in ((case.w, CASES[other].w), (case.sw, CASES[other].sw)):
                with mock.patch.dict(wt, {key: wt[wrong]}), self.assertRaisesRegex(ValueError, "preshuffle"):
                    weight._pack(wt, store, exp, DEVICE, projection=name)
                with mock.patch.object(wt[key], "nbytes", wt[key].nbytes - 1), self.assertRaises(ValueError):
                    weight._pack(wt, store, exp, DEVICE, projection=name)
            for attr, bad in (("ptr", store.data.ptr + 1), ("nbytes", 17 * PAGE), ("nbytes", 21 * PAGE - 1)):
                with mock.patch.object(store.data, attr, bad), self.assertRaises(ValueError):
                    weight._pack(wt, store, exp, DEVICE, projection=name)
        self.equal.assert_not_called()

    def test_partial_overlap_stops_before_verification(self):
        self.empty.side_effect = [Buffer(PAGE, 18 * PAGE), Buffer(17 * PAGE, 18 * PAGE)]
        with self.assertRaisesRegex(cal.CalibrationUnavailable, "overlapping"):
            self.invoke()
        self.verify.assert_not_called()

    def test_moved_store_after_parity(self):
        def move(*args, **kwargs):
            if self.verify.call_count == 19:
                kwargs["experiment"].weights[0].data.ptr += PAGE
            return True, {}

        self.verify.side_effect = move
        with self.assertRaises(ValueError):
            self.invoke()
        self.build.assert_not_called()

    def test_bad_repeat_stops_before_verification(self):
        read = self.probe.side_effect

        def flip(window):
            result = read(window)
            if self.probe.call_count == 2:
                result[0][0] ^= 1
                self.probe.evidence[-1]["phase"] = result[0].copy()
            return result

        self.probe.side_effect = flip
        with self.assertRaises(cal.CalibrationUnavailable):
            self.invoke(verify_only=True)
        self.verify.assert_not_called()

    def test_missing_queue_key_at_end_discards_reports(self):
        bad = observation()
        del bad["replay"][-1]["v"]
        self.observe.side_effect = [observation(), observation(), observation(), bad]
        with self.assertRaises(cal.CalibrationUnavailable):
            self.invoke()
        self.assertEqual(self.capture.call_count, 12)

    def test_failed_route_or_remote_parity_stops_before_rotations(self):
        for passed in (6, 18):
            self.verify.side_effect = [(True, {})] * passed + [(False, {})]
            with self.assertRaisesRegex(RuntimeError, "parity"):
                self.invoke()
            self.build.assert_not_called()
            self.verify.reset_mock()

    def test_failed_linear_round_trip_never_captures(self):
        self.equal.side_effect = lambda a, b: False
        with self.assertRaisesRegex(RuntimeError, "round trip"):
            self.invoke()
        self.capture.assert_not_called()
