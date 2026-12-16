"""Host-only joint BM128 placement, scratch metadata and fixed-endpoint crossover."""

import ctypes
import inspect
import json
import struct
import sys
import unittest
from itertools import count
from types import SimpleNamespace
from unittest import mock

if __package__:
    from . import test_mono_weight as fx
else:
    import test_mono_weight as fx


m, cal = fx.m, fx.cal
Buffer, DEVICE, PAGE, ROUTE = fx.Buffer, fx.DEVICE, fx.PAGE, fx.ROUTE
with mock.patch.dict(sys.modules, g1250_fam_attn_mono=m, g1250_mono_calibrate=cal, g1250_mono_dynamic=fx.dy):
    joint = fx.load("g1250_mono_joint")

JOINT = m.kernel_symbol(128, mode="joint_hw")
QY = m.kernel_symbol(128, mode="joint_qy_hw")
PROJECTIONS = ("wqb", "woa", "wob")
SELECTED = {key for case in fx.CASES.values() for key in (case.w, case.sw)}
CASES = {"route_aa": ("route", "route"), "route_vs_local": ("route", "local"),
         "local_vs_remote": ("local", "remote")}
SCRATCH = 90 << 20
PHASES = ((0x81234567, 5), (0x6badcafe, 2))


def base(index):
    # Each oversized allocation begins seven bytes into the preceding page.
    return (64 * (index + 1) + 1) * PAGE


def bank_bits(index, pages):
    return (1 << (pages - 1)) | (index + 1)


def record(bits, phases, reverse):
    fields = (*bits, *phases)
    masks = (0x1fffff, 0x1ffff, 0x1fffff, 0xffffffff, 7)
    if reverse:
        fields = tuple(x ^ mask for x, mask in zip(fields, masks, strict=True))
    return (*fields, 0, 0, 0)


class Scratch(Buffer):
    """Only the small byte writes are materialized. All slices share the same table."""

    def __init__(self, ptr, size, trace, table=None):
        super().__init__(ptr, size)
        self.trace = trace
        self.table = {} if table is None else table

    def __getitem__(self, s):
        return Scratch(self.ptr + s.start, s.stop - s.start, self.trace, self.table)

    def copy_(self, src):
        if len(src) != self.nbytes:
            raise ValueError("wrong metadata extent")
        self.table[self.ptr] = bytes(src)

    def tolist(self):
        self.trace.append(("read", self.ptr))
        return list(self.table.get(self.ptr, bytes(self.nbytes)))

    def zero_(self):
        self.trace.append(("zero", self.ptr))
        self.table.clear()


class TaggedSource(fx.Blocks, Buffer):
    """Use the weight fixture's subblock transforms for a real scatter/gather round trip."""

    def __init__(self, src, width):
        Buffer.__init__(self, src.ptr, src.nbytes, src.shape)
        fx.Blocks.__init__(self, [[i + 1] for i in range(src.nbytes // width)], width, src.shape)


class TaggedBank(Buffer):
    def __getitem__(self, s):
        return TaggedBank(self.ptr + s.start, s.stop - s.start)

    def index_copy_(self, dim, index, src):
        if dim != 0 or sorted(index) != list(range(self.nbytes // 16384)):
            raise ValueError("expected a permutation of the entire destination")
        self.scatter, self.width = index, src.width
        self.rows = dict(zip(index, src.rows(1), strict=True))

    def index_select(self, dim, index):
        if dim != 0:
            raise ValueError("expected granule rows")
        cells = [tag for i in index for tag in self.rows[i]]
        return fx.Blocks(cells, self.width, (len(index), 16384))


class JointTests(unittest.TestCase):
    def patch(self, obj, name, **kwargs):
        patcher = mock.patch.object(obj, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        self.handles = {m.kernel_symbol(bm): bm for bm in (16, 48, 80, 96, 128)}
        self.handles.update({ROUTE: 129, JOINT: 130})
        # The loaded functions keep their identities even if the caller relabels them.
        loaded = {fn: name.encode("ascii") for name, fn in self.handles.items()}
        loaded[131] = QY.encode("ascii")
        self.shim = mock.Mock(spec=["mono_check_fn", "mono_launch_cluster"])
        self.shim.mono_check_fn.side_effect = lambda fn, expected: int(loaded.get(fn) != expected)
        self.trace = []
        self.addresses = count(1 << 44, 128 << 20)
        self.cuda = mock.Mock()
        self.cuda.current_device.return_value = 0
        self.cuda.current_stream.return_value = object()
        self.cuda.is_current_stream_capturing.return_value = False
        self.empty = mock.Mock(side_effect=self.allocate)
        self.patch(Buffer, "dtype", new=mock.sentinel.uint8)
        torch = SimpleNamespace(device=fx.Device, Tensor=Buffer, cuda=self.cuda, empty=self.empty,
                                uint8=Buffer.dtype, long=mock.sentinel.long, cat=fx.Blocks.cat,
                                tensor=lambda values, **kw: values,
                                count_nonzero=lambda b: mock.Mock(item=lambda: sum(t != [0] for t in b.cells)),
                                equal=lambda a, b: a.shape == b.shape and a.cells == b.cells)
        self.patch(m, "torch", new=torch)
        self.probe = mock.Mock(evidence=[], side_effect=self.read)
        self.loader = self.patch(cal, "load_probe", return_value=self.probe)
        self.observe = self.patch(cal, "observe_dynamic", side_effect=lambda *a, **kw: fx.observation())
        self.verify = self.patch(m, "verify_bucket", return_value=(True, {"cos": 1.}))
        self.originals = []
        self.build = self.patch(m, "build_weight_set", side_effect=self.build_weights)
        self.graph = self.patch(m, "_ColdGraph", side_effect=AssertionError("unexpected capture"))

    def distinct(self, tensors):
        # Python object ids are not disjoint byte ranges for 40 MiB fake tensors.
        for tensor in tensors.values():
            if isinstance(tensor, Buffer):
                tensor.ptr = next(self.addresses)
        return tensors

    def build_weights(self, device, seed, include_dq):
        self.assertEqual(self.verify.call_count, 19)
        wt = self.distinct(fx.original_weights())
        self.originals.append(wt.copy())
        return wt

    def allocate(self, size, *, dtype, device):
        self.assertEqual((dtype, device), (Buffer.dtype, DEVICE))
        ptr = base(self.empty.call_count - 1) - PAGE + 7
        return Scratch(ptr, size, self.trace) if size == SCRATCH + PAGE - 1 else Buffer(ptr, size)

    def read(self, window):
        i = (self.probe.call_count - 1) // 2
        pages = window.nbytes // PAGE
        bits = PHASES[i][0] | (PHASES[i][1] << 32) if i < 2 else bank_bits(i, pages)
        phase = [(bits >> j) & 1 for j in range(pages)]
        self.probe.evidence.append(dict(phase=phase.copy(), raw=[1 - b for b in phase], weak=0,
                                        agree=[.95] * 8, label_xor=1, rotations=4))
        return phase, 0, [.95] * 8, 4

    def invoke(self, **kwargs):
        return joint.run_joint_only(self.shim, self.handles, DEVICE, "observer", "probe", **kwargs)

    def test_preconditions_before_observation(self):
        for name in tuple(self.handles):
            with self.subTest(missing=name), mock.patch.dict(self.handles), self.assertRaises(ValueError):
                del self.handles[name]
                self.invoke()
        with mock.patch.dict(self.handles), self.assertRaises(ValueError):
            self.handles[QY] = self.handles.pop(JOINT)
            self.invoke(verify_only=True)
        for extra in ({QY: 131}, {JOINT: ctypes.c_void_p(129)}, {JOINT: ctypes.c_void_p()}):
            with mock.patch.dict(self.handles, extra), self.assertRaises(ValueError):
                self.invoke()
        for opts in (dict(seq_len=True, verify_only=True), dict(seq_len=8.), dict(seq_len=6, verify_only=True),
                     dict(seq_len=4), dict(verify_only=1), dict(verify_only=None)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.invoke(**opts)
        with mock.patch.object(self.cuda, "current_device", return_value=1), self.assertRaises(ValueError):
            self.invoke()
        with mock.patch.object(self.cuda, "is_current_stream_capturing", return_value=True), \
                self.assertRaisesRegex(RuntimeError, "outside capture"):
            self.invoke()
        # __debug__ is a compile-time constant; exercise -O without starting a subprocess.
        namespace = vars(joint).copy()
        exec(compile(inspect.getsource(joint.run_joint_only), joint.__file__, "exec", optimize=1), namespace)
        with self.assertRaisesRegex(RuntimeError, "assertions enabled"):
            namespace["run_joint_only"](self.shim, self.handles, DEVICE, "observer", "probe")
        self.shim.mono_check_fn.assert_not_called()
        self.observe.assert_not_called()
        self.loader.assert_not_called()
        self.verify.assert_not_called()

    def test_mislabeled_handles_stop_before_observation(self):
        swapped = {m.kernel_symbol(16): 48, m.kernel_symbol(48): 16}
        for changes, verify_only in ((swapped, False), ({JOINT: ctypes.c_void_p(131)}, True)):
            with self.subTest(changes=changes), mock.patch.dict(self.handles, changes), \
                    self.assertRaisesRegex(ValueError, "HIP function handle does not match"):
                self.invoke(verify_only=verify_only)
        self.shim.mono_check_fn.assert_called_with(131, JOINT.encode("ascii"))
        self.observe.assert_not_called()
        self.loader.assert_not_called()
        self.verify.assert_not_called()
        self.shim.mono_launch_cluster.assert_not_called()

    def test_missing_identity_check_stops_before_observation(self):
        del self.shim.mono_check_fn
        with self.assertRaisesRegex(RuntimeError, "mono_check_fn"):
            self.invoke()
        self.observe.assert_not_called()
        self.loader.assert_not_called()
        self.verify.assert_not_called()
        self.shim.mono_launch_cluster.assert_not_called()

    def test_untrusted_second_scratch_read_stops_before_parity(self):
        def corrupt(window):
            phase, weak, agree, rotations = self.read(window)
            if self.probe.call_count == 4:  # Y repeat, including its last auxiliary bit.
                entry = self.probe.evidence[-1]
                if fault == "label_xor":
                    entry["label_xor"] = True
                elif fault == "weak":
                    entry["weak"] = weak = 1
                elif fault == "repeat":
                    phase[-1] ^= 1
                    entry["phase"][-1] ^= 1
                    entry["raw"][-1] ^= 1
                elif fault == "agree":
                    entry["agree"][0] = .96
                elif fault == "stale":
                    self.probe.evidence.pop()
                else:
                    entry[fault][0] ^= 1
            return phase, weak, agree, rotations

        self.probe.side_effect = corrupt
        for fault, reason in (("label_xor", "label basis"), ("weak", "weak page"), ("repeat", "unstable"),
                              ("raw", "normalization"), ("phase", "inconsistent"), ("agree", "inconsistent"),
                              ("stale", "missing fresh")):
            self.probe.reset_mock()
            with self.subTest(fault=fault), self.assertRaisesRegex(cal.CalibrationUnavailable, reason):
                self.invoke(verify_only=True)
            self.assertEqual(self.probe.call_count, 4)
            self.verify.assert_not_called()

    def test_overlapping_live_allocations_stop_before_parity(self):
        # Overlap just the final page: X/Y scratch, scratch/bank, bank/bank, then Y's last bank/X's first.
        for victim, owner, pages in ((1, 0, 45), (2, 1, 45), (3, 2, 21), (97, 2, 21)):
            def overlap(size, **kwargs):
                raw = self.allocate(size, **kwargs)
                if self.empty.call_count == victim + 1:
                    raw.ptr = base(owner) + (pages - 1) * PAGE
                return raw

            self.empty.reset_mock()
            self.probe.reset_mock()
            self.empty.side_effect = overlap
            with self.subTest(victim=victim), self.assertRaisesRegex(ValueError, "overlapping joint"):
                self.invoke()
            self.assertEqual(self.empty.call_count, victim + 1)
            self.verify.assert_not_called()

    def test_joint_scatter_padding_record_and_kernarg(self):
        scratch = m.JointScratch(Scratch(PAGE, SCRATCH, self.trace), *PHASES[0], PAGE)
        wt = self.distinct(fx.original_weights())
        bits = (0x123456, 0x13579, 0x1abcde)
        triple = tuple(m.PageStore(TaggedBank(base(i), fx.CASES[name].pages * PAGE), bits[i])
                       for i, name in enumerate(PROJECTIONS))
        for name, case in fx.CASES.items():
            wt[case.w] = TaggedSource(wt[case.w], 16384 if name == "woa" else 2048)
            wt[case.sw] = TaggedSource(wt[case.sw], 16384 if name == "woa" else 4)
        act = self.distinct(fx.activation())
        act.update(scratch=scratch.data, _aid_scratch=scratch)
        for reverse, slot in ((False, 7), (True, 15)):
            act["_joint_reverse"] = reverse
            exp = m.Experiment("joint_hw", scratch=scratch, weights=triple, reverse=reverse)
            placed = m.place_joint_weights(wt, triple, scratch, slot, reverse=reverse)
            words = record(bits, PHASES[0], reverse)
            self.assertEqual(placed["_joint_rotation"], m.JointRotation(slot, *triple, words))
            for i, name in enumerate(PROJECTIONS):
                case = fx.CASES[name]
                prefix = "" if name == "woa" else "B_"
                for key, kind in ((case.w, "W"), (case.sw, "SW")):
                    indices = m.queue.granule_indices(prefix + kind, words[i])
                    self.assertEqual(placed[key].scatter, indices)
                if name != "woa":
                    # Gather the physical scale rows independently of the launcher's inverse.
                    sw = placed[case.sw]
                    live = [tag != [0] for j in sw.scatter for tag in sw.rows[j]]
                    expected = ([True] * 10 + [False] * 6) * 1024 if name == "wqb" else (
                        [True] * 5120 + [False] * 3072) * 2
                    self.assertEqual(live, expected)
            m.write_joint_record(scratch, slot, words)
            address = scratch.base + SCRATCH - 2048 + 32 * slot
            self.assertEqual(scratch.data.table, {address: struct.pack("<8I", *words)})
            m._verify_joint_record(scratch, slot, words)
            buf = m.pack_mono_kernarg(act, placed, 128, experiment=exp)
            self.assertEqual(buf[284:], struct.pack("<I", slot))
            for store in triple:
                with mock.patch.object(act["h_in"], "ptr", store.data.ptr + store.data.nbytes - 1), \
                        self.assertRaisesRegex(ValueError, "overlapping"):
                    m.pack_mono_kernarg(act, placed, 128, experiment=exp)
            scratch.data.zero_()
            with self.assertRaisesRegex(ValueError, "stale joint metadata"):
                m._verify_joint_record(scratch, slot, words)
            with self.assertRaisesRegex(ValueError, "stale joint metadata"):
                m.pack_mono_kernarg(act, placed, 128, experiment=exp)

        with mock.patch.object(m, "place_weights") as scatter:
            for i, store in enumerate(triple):
                other = triple[i - 1].data
                with mock.patch.object(store.data, "ptr", other.ptr + other.nbytes - PAGE), \
                        self.assertRaisesRegex(ValueError, "overlapping"):
                    m.place_joint_weights(wt, triple, scratch, slot=0)
            scatter.assert_not_called()

    def check_calibration(self, result, verify_only, seq):
        self.assertCountEqual(self.shim.mono_check_fn.call_args_list,
                              [mock.call(fn, name.encode("ascii")) for name, fn in self.handles.items()])
        json.dumps(result, allow_nan=False)
        self.assertIs(result["verify_only"], verify_only)
        self.assertEqual(result["seq_len"], seq)
        self.assertGreaterEqual(result["probe_s"], 0)
        self.loader.assert_called_once_with("probe")
        self.assertEqual(self.observe.call_args_list, [mock.call("observer", DEVICE, samples=4, graph_nodes=16)] * 4)
        self.assertEqual(list(result["observations"]), ["before_probes", "after_probes", "after_verification", "end"])
        self.assertEqual(list(result["scratch"]), ["X", "Y"])
        self.assertEqual(list(result["weights"]), ["X"] if verify_only else ["X", "Y"])

        def reads(i, size, offset=0):
            first, second = self.probe.call_args_list[2 * i:2 * i + 2]
            window = first.args[0]
            self.assertIs(second.args[0], window)
            self.assertEqual((window.ptr, window.nbytes), (base(i) + offset, size))
            return self.probe.evidence[2 * i:2 * i + 2]

        calls = self.verify.call_args_list
        self.assertEqual(len(calls), 19)
        self.assertEqual([c.args[1:4] for c in calls[:7]], [(16, 16, 16), (48, 48, 36), (80, 80, 72),
                         (96, 96, 96), (48, 48, 35), (128, 128, 128), (129, 128, 128)])
        self.assertEqual([c.kwargs["adversarial"] for c in calls], [False] * 4 + [True] + [False] * 14)
        self.assertEqual([c.kwargs["seq_len"] for c in calls[:7]], [None] * 5 + [None if seq == 8 else seq] * 2)
        self.assertEqual([c.kwargs["experiment"] for c in calls[:7]], [m.STOCK] * 6 + [m.Experiment("route_hw")])
        for side, endpoint in enumerate("XY"):
            batch = calls[7 + 6 * side:13 + 6 * side]
            exp = batch[0].kwargs["experiment"]
            store = exp.scratch
            self.assertEqual((store.base, store.data.ptr, store.data.nbytes), (base(side), base(side), SCRATCH))
            self.assertEqual((store.arena_bits, store.aux_bits), PHASES[side])
            self.assertEqual(result["scratch"][endpoint], dict(first_page=8, arena_bits=store.arena_bits,
                             aux_bits=store.aux_bits, reads=reads(side, 70 << 20, 16 << 20)))
            self.assertEqual([(c.args[3], c.kwargs["seq_len"]) for c in batch],
                             [(128, None), (128, 4), (128, 2), (128, 1), (97, 6), (96, 6)])
            self.assertEqual(exp, m.Experiment("joint_hw", scratch=store, weights=exp.weights, reverse=bool(side)))
            for call in batch:
                self.assertEqual(call.args[1:3], (130, 128))
                self.assertEqual(call.kwargs["experiment"], exp)
            first = 2 if verify_only else 2 + 48 * side
            for i, (bank, name) in enumerate(zip(exp.weights, PROJECTIONS, strict=True), first):
                pages = fx.CASES[name].pages
                self.assertEqual((bank.data.ptr, bank.data.nbytes, bank.bits),
                                 (base(i), pages * PAGE, bank_bits(i, pages)))
            if verify_only and side:
                self.assertIs(exp.weights, calls[7].kwargs["experiment"].weights)
                continue
            triples = result["weights"][endpoint]
            self.assertEqual(len(triples), 1 if verify_only else 16)
            for slot, triple in enumerate(triples):
                self.assertEqual(triple, {name: reads(first + 3 * slot + j, fx.CASES[name].pages * PAGE)
                                          for j, name in enumerate(PROJECTIONS)})
        self.assertEqual(self.empty.call_count, 5 if verify_only else 98)
        self.assertEqual(self.probe.call_count, 2 * self.empty.call_count)

    def test_verify_only_double_reads_one_triple_and_both_workspaces(self):
        with mock.patch.object(joint, "perf_counter", side_effect=[10., 12.5]):
            result = self.invoke(verify_only=True, seq_len=2)
        self.check_calibration(result, True, 2)
        self.assertEqual(result["probe_s"], 2.5)
        self.assertNotIn("comparisons", result)
        self.build.assert_not_called()
        self.graph.assert_not_called()

    def test_failed_remote_parity_never_builds_rotations(self):
        self.verify.side_effect = [(True, {})] * 18 + [(False, {"cos": 0.})]
        with self.assertRaisesRegex(RuntimeError, "parity.*joint_hw.*reverse=True"):
            self.invoke()
        self.build.assert_not_called()
        self.graph.assert_not_called()

    def check_rotation(self, act, exp, wt, side, slot, role):
        original = self.originals[slot]
        linear = role == "route"
        self.assertEqual(set(wt) - set(original), set() if linear else {"_joint_rotation"})
        for key, src in original.items():
            self.assertEqual(src.payload, id(src))
            self.assertEqual(wt[key].payload, src.payload)
            if key not in SELECTED:
                self.assertIs(wt[key], src)
        route = dict(act, _aid_scratch=None, _joint_reverse=False)
        expected = bytearray(m.pack_mono_kernarg(route, original, 128, experiment=m.Experiment("route_hw")))
        first = 2 + 48 * side + 3 * slot
        bits = [bank_bits(first + i, fx.CASES[name].pages) for i, name in enumerate(PROJECTIONS)]
        words = record(bits, PHASES[side], role == "remote")
        for i, name in enumerate(PROJECTIONS):
            case = fx.CASES[name]
            ptr, size = base(first + i), (case.pages - 1) * PAGE
            struct.pack_into("<QQ", expected, 8 * case.slot, ptr, ptr + size)
            sw_size = 32768 if name == "woa" else (40960 if linear else 65536)
            self.assertEqual((wt[case.w].nbytes, wt[case.sw].nbytes), (size, sw_size))
            for key, kind in ((case.w, "W"), (case.sw, "SW")):
                kind = kind if name == "woa" else "B_" + kind
                self.assertEqual(wt[key].scatter, None if linear else (kind, words[i]))
        if not linear:
            self.assertEqual(wt["_joint_rotation"].record, words)
            struct.pack_into("<I", expected, 284, slot)
        self.assertEqual(m.pack_mono_kernarg(act, wt, 128, experiment=exp), expected)

    def test_real_cross_retires_graphs_clears_then_repacks_fixed_endpoints(self):
        # Only abstract the B subblock transforms here; the tagged test exercises the real ones.
        def resize(src, size, shape=()):
            dst = Buffer(size=size, shape=shape)
            dst.copy_(src)
            return dst

        self.patch(m, "_b_weight_units", new=lambda name, w, sw: (w, resize(sw, 65536)))
        self.patch(m, "_inverse_b_weight_units", new=lambda name, w, sw: (w, resize(sw, 40960, fx.CASES[name].sw_shape)))
        self.patch(m, "granule_index", new=lambda kind, bits, device: (kind, bits))
        m.torch.equal = lambda a, b: (a.payload, a.nbytes, a.shape) == (b.payload, b.nbytes, b.shape)
        destinations = m._weight_destinations
        acts = []

        def prepare(wt, store, layout, *, linear=False):
            self.trace.append(("linear" if linear else "scatter", store.data.ptr))
            return destinations(wt, store, layout, linear=linear)

        def activate(device, bm, rows, seq, exp):
            self.assertEqual((device, bm, rows, seq, exp.mode), (DEVICE, 128, 128, 8, "joint_hw"))
            act = self.distinct(fx.activation())
            act.update(scratch=exp.scratch.data, _aid_scratch=exp.scratch)
            act["scratch"].zero_()
            acts.append(act)
            return act

        def capture(shim, fn, bm, rows, sets, device, seq, *, threads, experiment, act):
            comparison, k = divmod(self.graph.call_count - 1, 4)
            a, b = list(CASES.values())[comparison]
            role, side = (a, b, b, a)[k], k % 2
            workspace = self.verify.call_args_list[7 + 6 * side].kwargs["experiment"].scratch
            bound = None if role == "route" else workspace
            self.assertIs(act, acts[2 * comparison + side])
            self.assertIs(act["scratch"], workspace.data)
            self.assertIs(act["_aid_scratch"], bound)
            self.assertIs(experiment.scratch, bound)
            self.assertIs(experiment.reverse, role == "remote")
            self.assertEqual((fn, bm, rows, device, threads, seq), (129 if bound is None else 130, 128, 128, DEVICE, 512, 8))
            self.assertEqual(len(sets), 16)
            self.trace.append(("capture", workspace.base))
            for slot, wt in enumerate(sets):
                self.check_rotation(act, experiment, wt, side, slot, role)
            leg = mock.Mock(act=act, timed_hw=(0x487, (1, 16)))
            leg.time_block.return_value = (100., 100.)
            leg.post_replay_clock.return_value = (2., 2.4)
            leg.graph.reset.side_effect = lambda: self.trace.append(("reset", workspace.base))
            return leg

        self.patch(m, "_weight_destinations", new=prepare)
        self.patch(m, "_cold_activation_set", new=activate)
        self.graph.side_effect = capture
        result = self.invoke(verify_only=False)
        self.check_calibration(result, False, 8)
        self.assertEqual(self.build.call_args_list, [mock.call(DEVICE, seed=1000 + i, include_dq=False) for i in range(16)])
        self.assertIs(result["qualified"], True)
        self.assertEqual(result["exclusions"], [])
        self.assertEqual(list(result["comparisons"]), list(CASES))
        expected = []
        for name, roles in CASES.items():
            report = result["comparisons"][name]
            self.assertEqual(report["roles"], dict(zip("AB", roles)))
            self.assertEqual((report["n_pairs"], report["n_replays"], report["rotations"]), (16, 6, 16))
            self.assertEqual([p["labels"] for p in report["preparation"]], ["AB", "BA"])
            self.assertEqual(len(report["crossed_change_pct"]), 8)
            self.assertEqual([p["order"] for p in report["pairs"]], ["AB", "BA"] * 4 + ["BA", "AB"] * 4)
            for label, role in zip("AB", roles):
                self.assertEqual(report[label]["kernel"], ROUTE if role == "route" else JOINT)
                self.assertIs(report[label]["reverse"], role == "remote")
                self.assertEqual([p[label]["endpoint"] for p in report["pairs"]],
                                 ["X"] * 8 + ["Y"] * 8 if label == "A" else ["Y"] * 8 + ["X"] * 8)
            for phase in (roles, roles[::-1]):
                expected.extend(("zero", base(i)) for i in range(2))
                for side, role in enumerate(phase):
                    op = "linear" if role == "route" else "scatter"
                    expected.extend((op, base(2 + 48 * side + j)) for j in range(48))
                    if role != "route":
                        expected.extend(("read", base(side) + SCRATCH - 2048 + 32 * j) for j in range(16))
                for side, role in enumerate(phase):
                    expected.append(("capture", base(side)))
                    if role != "route":  # pack_mono_kernarg reads each slot again at capture.
                        expected.extend(("read", base(side) + SCRATCH - 2048 + 32 * j) for j in range(16))
                expected.extend(("reset", base(i)) for i in range(2))
        self.assertEqual(self.trace, expected)

    @staticmethod
    def reports(aa):
        return [dict(comparison=name, median_abs_crossed_change_pct=aa if name == "route_aa" else 3.,
                     pairs=[dict(A=dict(event_us=130.), B=dict(event_us=130.)) for _ in range(16)]) for name in CASES]

    def test_strict_quality_gates_keep_every_pair_and_comparison(self):
        for aa, spike in ((1., None), (1., "B"), (1.01, None), (1.01, "A")):
            reports = self.reports(aa)
            exclusions = []
            if aa > 1:
                exclusions.append(dict(comparison="route_aa", reason="median_abs_crossed_change_pct_gt_1"))
            if spike:
                reports[1]["pairs"][-1][spike]["event_us"] = 130.01
                exclusions.append(dict(comparison="route_vs_local", reason="event_us_gt_130"))
            self.verify.reset_mock()
            self.probe.reset_mock()
            with self.subTest(aa=aa, spike=spike), mock.patch.object(m, "_cross_pair", side_effect=reports) as cross:
                result = self.invoke()
            self.assertEqual(cross.call_count, 3)
            self.assertIs(result["qualified"], not exclusions)
            self.assertEqual(result["exclusions"], exclusions)
            self.assertEqual(list(result["comparisons"]), list(CASES))
            for report in reports:
                name = report["comparison"]
                self.assertEqual(result["comparisons"][name]["pairs"], report["pairs"])
                self.assertEqual(len(report["pairs"]), 16)
            if spike:
                self.assertEqual(result["comparisons"]["route_vs_local"]["pairs"][-1][spike]["event_us"], 130.01)

    def test_noise_does_not_mask_timing_failure_or_final_counterexample(self):
        error = RuntimeError("HIP replay failed")
        with mock.patch.object(m, "_cross_pair", side_effect=[self.reports(2.)[0], error]) as cross, \
                self.assertRaises(RuntimeError) as raised:
            self.invoke()
        self.assertIs(raised.exception, error)
        self.assertEqual(cross.call_count, 2)
        bad = fx.observation()
        bad["replay"][-1]["decision"] = "counterexample"
        self.observe.side_effect = [fx.observation() for _ in range(3)] + [bad]
        self.verify.reset_mock()
        self.probe.reset_mock()
        with mock.patch.object(m, "_cross_pair", side_effect=self.reports(2.)) as cross, \
                self.assertRaisesRegex(cal.CalibrationUnavailable, "counterexample"):
            self.invoke()
        self.assertEqual(cross.call_count, 3)


if __name__ == "__main__":
    unittest.main()
