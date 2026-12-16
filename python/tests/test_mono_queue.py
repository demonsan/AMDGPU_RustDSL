"""Host-only BM128 contracts. No PyTorch, AITER, toolchain or GPU required."""

import importlib.util
import json
import struct
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


path = Path(__file__).resolve().parents[2] / "tools/mi450/g1250_fam_attn_mono.py"
spec = importlib.util.spec_from_file_location("attn_mono", path)
mono = importlib.util.module_from_spec(spec)
with mock.patch.dict(sys.modules, torch=mock.MagicMock()):
    spec.loader.exec_module(mono)
q = mono.queue


def profile():
    homes = [0, 1] * 8
    return dict(schema="mono.cluster-home/1", basis="aiter.probe_phase", grid=256, threads=512,
                cluster=[16, 1, 1], direct=[homes, homes], replay=[homes, homes])


class QueueTests(unittest.TestCase):
    def test_all_codes(self):
        permutations = set()
        for code in range(1024):
            b, flips = divmod(code, 256)
            tasks = tuple(q.task_cluster(c, b, flips) for c in range(16))
            permutations.add(tasks)
            self.assertEqual(sorted(tasks), list(range(16)))
            homes = [t >> 3 for t in tasks]
            self.assertEqual(sum(homes), 8)
            key = q.fit_route(homes)
            for c, task in enumerate(tasks):
                self.assertEqual(q.task_cluster(c, *key) >> 3, homes[c])
                self.assertEqual(tasks[c ^ (1 << b)], task ^ 8)
                self.assertEqual(q.task_cluster(c, b, flips ^ 255), task ^ 8)
        self.assertEqual(len(permutations), 1024)
        self.assertEqual(q.fit_route([0] * 8 + [1] * 8), (3, 0))
        self.assertEqual(q.route_key("route"), (3, 0))

    def test_control_bounds(self):
        self.assertEqual(q.aid_control("aid", (3, 255), 0x1FFFF, 7), 0x3FFFFFFF)
        for key in ((-1, 0), (4, 0), (True, 0), (0, -1), (0, 256), (0, 1.0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.aid_control("route", key)
        for w, a in ((-1, 0), (1 << 17, 0), (False, 0), (0, -1), (0, 8), (0, True)):
            with self.subTest(w=w, a=a), self.assertRaises(ValueError):
                q.aid_control("aid", (0, 0), w, a)

    def test_evidence(self):
        homes = [0, 1] * 8
        self.assertEqual(q.fit_profile(profile()), (0, 0))
        for changes in (
            dict(schema="other"), dict(basis="ttmp9"), dict(grid=256.0), dict(threads=256),
            dict(cluster=[16, True, 1]), dict(cluster=[8, 1, 1]), dict(replay=[homes]),
            dict(direct=[homes, homes[::-1]]), dict(replay=[homes[::-1]] * 2),
            dict(replay=[homes, [False, 1] * 8]), dict(direct=[homes, homes[:-1]]),
        ):
            with self.subTest(changes=changes), self.assertRaises(q.CalibrationUnavailable):
                q.fit_profile({**profile(), **changes})
        for bad in ([0] * 16, [0] * 7 + [1, 0] + [1] * 7, [2, 0] * 8):
            with self.assertRaises(q.CalibrationUnavailable):
                q.fit_route(bad)
        with self.assertRaises(q.CalibrationUnavailable):
            q.route_key("aid")
        with mock.patch.object(Path, "read_text", side_effect=FileNotFoundError), self.assertRaises(q.CalibrationUnavailable):
            q.route_key("aid_gl2", "missing")
        text = json.dumps({**profile(), "metadata": {"direct": "probe", "temperature": 42.5}})
        with mock.patch.object(Path, "read_text", return_value=text):
            self.assertEqual(q.route_key("aid_s5", "profile", reverse=True), (0, 255))
        with self.assertRaises(ValueError):
            q.route_key("route", reverse=True)

    def test_granule_scatter_gather(self):
        for kind, count, field in (("W", 2048, 0), ("SW", 2, 16), ("A", 256, 17), ("SA", 8, 19)):
            # Distinct byte sentinels at both ends of each logical 16 KiB row.
            rows = [struct.pack("<H", i) + bytes(q.GRANULE - 4) + struct.pack(">H", i) for i in range(count)]
            for phases in (0, 0x55555, 0xAAAAA, 0xFFFFF):
                index = q.granule_indices(kind, phases)
                self.assertEqual(sorted(index), list(range(count)))
                packed = [None] * count
                for g, physical in enumerate(index):
                    domain, u = divmod(g, count // 2)
                    page, slot = divmod(u, 64)
                    self.assertEqual(physical // 2, u)
                    self.assertEqual((physical ^ (slot >> 2) ^ (slot >> 5) ^ (phases >> (field + page))) & 1, domain)
                    packed[physical] = rows[g]
                self.assertEqual([packed[p] for p in index], rows)

    def test_untrusted_probe(self):
        good = [0.9] * 8
        for phase, weak, agreement in (
            (None, 0, good), ([0], 0, good), ([0, 1, 2], 0, good), ([[1]] * 3, 0, good),
            ([1] * 3, 1, good), ([1] * 3, 10**5000, good), ([1] * 3, 0, good[:-1]),
            *(([1] * 3, 0, good[:7] + [x]) for x in (0.89, float("nan"), float("inf"), float("-inf"), 10**400)),
        ):
            with self.assertRaises(q.CalibrationUnavailable):
                q.probe_bits((phase, weak, agreement, None), 3)


class Buffer:
    """Address-only byte view; slicing never allocates device or host data."""
    dtype = mono.torch.uint8

    def __init__(self, ptr, size):
        self.ptr, self.nbytes = ptr, size

    def __eq__(self, other):
        raise AssertionError("compare store identity, not tensor values")

    def data_ptr(self):
        return self.ptr

    def numel(self):
        return self.nbytes

    def is_contiguous(self):
        return True

    def __getitem__(self, s):
        assert 0 <= s.start <= s.stop <= self.nbytes
        return Buffer(self.ptr + s.start, s.stop - s.start)


def emitted(name, routed):
    """Single-kernel gfx1250 own output, including the entire unpadded payload."""
    asm = "    tensor_load_to_lds s[0:3], s[4:11] scope:SCOPE_DEV\n" * 9
    asm += f""".amdgpu_metadata
---
amdhsa.kernels:
  - .name: {name}
    .symbol: {name}.kd
    .kernarg_segment_size: 288
    .group_segment_fixed_size: 327680
    .private_segment_fixed_size: 0
    .max_flat_workgroup_size: 512
    .vgpr_count: 256
    .sgpr_spill_count: 0
    .vgpr_spill_count: 0
    .cluster_workgroups: 16
    .args:
"""
    for i in range(33):
        asm += (f'      - .name: "ptr{i}"\n        .offset: {8 * i}\n        .size: 8\n'
                '        .value_kind: global_buffer\n        .address_space: global\n')
    scalars = ["m_rows", "kv_rows", "win_rows", "max_pos", "sm_scale"]
    if routed:
        scalars.append("aid_control")
    for i, arg in enumerate(scalars):
        dtype = "f32" if arg == "sm_scale" else "i32"
        asm += (f'      - .name: "{arg}"\n        .offset: {264 + 4 * i}\n        .size: 4\n'
                f'        .value_kind: by_value\n        .value_type: {dtype}\n')
    return asm + "amdhsa.target: amdgcn-amd-amdhsa--gfx1250\namdhsa.version:\n  - 1\n  - 2\n...\n.end_amdgpu_metadata\n"


class LauncherTests(unittest.TestCase):
    def check_emit(self, name, asm, stderr="", *, valid=False):
        result = SimpleNamespace(stdout=asm, stderr=stderr)
        with mock.patch.object(mono.subprocess, "run", return_value=result) as run, mock.patch.object(Path, "write_text") as write:
            if valid:
                self.assertEqual(mono.compile_mono_kernel(path.parent, "amdc", name, path.parent), path.with_name(name + ".co"))
                write.assert_called_once_with(asm)
                self.assertEqual(run.call_count, 2)
            else:
                with self.assertRaises(ValueError):
                    mono.compile_mono_kernel(path.parent, "amdc", name, path.parent)
                write.assert_not_called()
                run.assert_called_once()

    def test_experiment_emit_abi(self):
        for mode in q.EXPERIMENTS:
            name = mono.kernel_symbol(128, mode=mode)
            routed = mode in ("route", "aid", "aid_gl2", "aid_s5")
            asm = emitted(name, routed)
            with self.subTest(mode=mode):
                self.check_emit(name, asm, valid=True)
                self.check_emit(name, emitted(name, not routed))
                self.check_emit(name, asm.replace(name + ".kd", name + "_other.kd"))
                if routed:
                    self.check_emit(name, asm.replace('"aid_control"', '"aid_phases"'))

        name = mono.kernel_symbol(128, mode="aid")
        asm = emitted(name, True)
        control = asm[asm.index('      - .name: "aid_control"'):asm.index("amdhsa.target:")]
        for old, new in (("aid_control", "alias"), ("284", "280"), ("size: 4", "size: 8"),
                         ("by_value", "global_buffer"), ("i32", "f32"), (control, control * 2),
                         (control, control + control.replace("aid_control", "alias"))):
            with self.subTest(change=new):
                self.check_emit(name, asm.replace(control, control.replace(old, new)))
        self.check_emit(name, asm.replace("sm_scale", "aid_control"))
        self.check_emit(name, asm.replace(".offset: 280", ".offset: 282"))

    def test_experiment_emit_safety(self):
        name = mono.kernel_symbol(128, mode="kcluster")
        asm = emitted(name, False)
        load = asm.splitlines(keepends=True)[0]
        for old, new in (("sgpr_spill_count: 0", "sgpr_spill_count: 1"), ("vgpr_spill_count: 0", "vgpr_spill_count: 1"),
                         (load, ""), (load, load * 2), ("SCOPE_DEV", "SCOPE_SE"), ("SCOPE_DEV", "SCOPE_DEV nv"),
                         ("SCOPE_DEV", "SCOPE_DEV th:TH_LOAD_NT")):
            with self.subTest(change=new):
                self.check_emit(name, asm.replace(old, new, 1))
        for op in ("s_get_shader_cycles_u64", "s_memtime"):
            self.check_emit(name, f"    {op} s[0:1]\n" + asm)
        fallback = "sched: falling back to the unscheduled code (allocation failed)\n"
        self.check_emit(name, asm, fallback)
        for suffix in ("", "_w8_stamps"):
            stock = mono.kernel_symbol(128, suffix)
            text = emitted(stock, False).replace("workgroup_size: 512", f"workgroup_size: {mono.kernel_threads(stock)}")
            self.check_emit(stock, text, fallback, valid=True)

    def test_probe_windows_and_capture(self):
        page = q.PAGE
        probe = mock.Mock(side_effect=[([1] + [0] * 15 + [1], 0, [1.] * 8, None), ([1, 0, 1], 0, [1.] * 8, None)])
        with mock.patch.object(mono.torch, "empty", side_effect=lambda n, **kw: Buffer(123, n)), \
                mock.patch.object(mono.torch.cuda, "is_current_stream_capturing", side_effect=[False, False, True]):
            w = mono.probe_store(None, probe)
            a = mono.probe_store(None, probe, scratch=True)
            with self.assertRaises(q.CalibrationUnavailable):
                mono.probe_store(None, probe)
        self.assertEqual([(c.args[0].ptr, c.args[0].nbytes) for c in probe.call_args_list],
                         [(w.data.ptr, 17 * page), (a.data.ptr + (80 << 20), 3 * page)])
        self.assertEqual((w.data.ptr, a.data.ptr, a.data.nbytes), (page, page, 90 << 20))
        self.assertEqual((w.bits, a.bits), (0x10001, 5))

    def test_control_per_rotation_and_layout_guards(self):
        stub = Buffer(123, 256)
        scratch = mono.PageStore(Buffer(q.PAGE, 90 << 20), 5)
        act = defaultdict(lambda: stub, scratch=scratch.data, m_rows=96, kv_rows=4096, win_rows=512, max_pos=1024, sm_scale=0.1)
        wt = defaultdict(lambda: stub)

        def control(exp):
            buf = mono.pack_mono_kernarg(act, wt, 128, experiment=exp)
            self.assertEqual(len(buf), 288)
            return struct.unpack_from("<I", buf, 284)[0]

        for mode in (None, "s5", "gl2", "kcluster"):
            act["_kcluster"] = mode == "kcluster"
            self.assertEqual(control(mono.Experiment(mode)), 0)
        act["_kcluster"] = False
        self.assertEqual(control(mono.Experiment("route", (3, 0))), 0x30000000)
        stores = tuple(mono.PageStore(Buffer((64 + i * 17) * q.PAGE, 17 * q.PAGE), bits)
                       for i, bits in enumerate((0x10001, 2)))
        exp = mono.Experiment("aid", (2, 0x53), scratch, stores)
        with self.assertRaises(ValueError):
            control(exp)
        act["_aid_scratch"] = scratch
        with self.assertRaises(ValueError):
            control(mono.STOCK)
        with self.assertRaises(ValueError):
            control(exp)
        for store in stores:
            wt.update(_aid_weights=store, wo_a_w=store.data[0:16 * q.PAGE],
                      wo_a_s=store.data[16 * q.PAGE:16 * q.PAGE + 32768])
            self.assertEqual(control(exp), 0x25300000 | (5 << 17) | store.bits)
            self.assertEqual(control(exp._replace(key=(2, 0xAC))) ^ control(exp), 255 << 20)
        with self.assertRaisesRegex(ValueError, "already placed"):
            mono.place_weights(wt, stores[0])
        with self.assertRaises(ValueError):
            control(exp._replace(weights=(store._replace(),)))  # equal fields, not the probed object
        with mock.patch.dict(wt, _aid_weights=stores[0]), self.assertRaises(ValueError):
            control(exp)  # tag from one rotation, views from the other
        with mock.patch.dict(act, scratch=Buffer(scratch.data.ptr, scratch.data.nbytes)), self.assertRaises(ValueError):
            control(exp)
        for view in (scratch.data, store.data, wt["wo_a_w"], wt["wo_a_s"]):
            for attr, value in (("nbytes", view.nbytes - 1), ("dtype", object()), ("is_contiguous", lambda: False)):
                with self.subTest(ptr=view.ptr, attr=attr), mock.patch.object(view, attr, value), self.assertRaises(ValueError):
                    control(exp)
        for ptr in (0, q.PAGE + 1):
            with mock.patch.object(scratch.data, "ptr", ptr), self.assertRaises(ValueError):
                control(exp)
            with mock.patch.object(store.data, "ptr", ptr), mock.patch.object(wt["wo_a_w"], "ptr", ptr), \
                    mock.patch.object(wt["wo_a_s"], "ptr", ptr + 16 * q.PAGE), self.assertRaises(ValueError):
                control(exp)
        with self.assertRaises(ValueError):
            mono.pack_mono_kernarg(act, wt, 96, experiment=exp)
        wt["wo_a_w"] = stub
        with self.assertRaises(ValueError):
            control(exp)
        del act["_aid_scratch"]
        with self.assertRaises(ValueError):
            control(mono.STOCK)

    def test_ticket_layouts(self):
        ctr = mock.Mock()
        for local, pairs in ((True, [16, 0] * 3 + [8, 8] * 3 + [16, 0] * 2 + [0, 0]),
                             (False, [16, 0] * 4 + [8, 8] * 3 + [16, 0] * 2)):
            act = {"sync_ctr": ctr, "_kcluster": local}
            values = [x * 3 for x in pairs] + [0] * 46
            ctr.tolist.return_value = values
            mono.check_sync(act, 3)
            with self.assertRaises(RuntimeError):
                mono.check_sync({**act, "_kcluster": not local}, 3)
            for word in (0, 16, 17, 63):
                values[word] += 1
                with self.assertRaises(RuntimeError):
                    mono.check_sync(act, 3)
                values[word] -= 1

    @mock.patch("builtins.print")
    def test_invalid_profile_skips_before_probe(self, output):
        args = SimpleNamespace(bm128_experiment="aid", aid_profile="profile", aid_reverse=False, verify_only=True)
        module = "aiter.ops.flydsl.kernels.iod_loc_probe"
        valid = json.dumps(profile())
        conflicting = json.dumps([[1, 0] * 8] * 2)

        def check_skip(text):
            output.reset_mock()
            with mock.patch.object(Path, "read_text", return_value=text), \
                    mock.patch.dict(sys.modules, {module: mock.Mock()}), mock.patch.object(mono, "probe_store") as probe:
                self.assertIs(mono.prepare_experiment(args, None), mono.STOCK)
                probe.assert_not_called()
                self.assertIn("[SKIP]", output.call_args.args[0])

        for field in (
            '"direct":' + conflicting,  # Last-key-wins would retain the valid direct samples.
            '"metadata":{"run":1,"run":2}',
            '"metadata":NaN', '"metadata":Infinity', '"metadata":-Infinity', '"metadata":',
        ):
            with self.subTest(field=field[:32]):
                check_skip('{' + field + ',' + valid[1:])

        with mock.patch.object(q.json, "loads", side_effect=RecursionError) as loads:
            check_skip(valid)
            loads.assert_called_once()

    @mock.patch("builtins.print")
    def test_fallback_not_hip_retry(self, output):
        args = SimpleNamespace(bm128_experiment="aid", aid_profile=None, aid_reverse=False, verify_only=True)
        self.assertIs(mono.prepare_experiment(args, None), mono.STOCK)
        self.assertIn("[SKIP]", output.call_args.args[0])
        args.aid_profile = "profile"
        module = "aiter.ops.flydsl.kernels.iod_loc_probe"
        with mock.patch.object(Path, "read_text", return_value=json.dumps(profile())):
            with mock.patch.dict(sys.modules, {module: None}):
                self.assertIs(mono.prepare_experiment(args, None), mono.STOCK)
            with mock.patch.dict(sys.modules, {module: mock.Mock()}), mock.patch.object(mono, "probe_store") as probe:
                probe.side_effect = [mock.Mock(), q.CalibrationUnavailable("weak"), RuntimeError("HIP error")]
                self.assertIs(mono.prepare_experiment(args, None), mono.STOCK)
                with self.assertRaisesRegex(RuntimeError, "HIP error"):
                    mono.prepare_experiment(args, None)
                self.assertEqual(probe.call_count, 3)

    @mock.patch("builtins.print")
    def test_compile_only_and_bucket_isolation(self, _output):
        args = SimpleNamespace(compile_only=True, repo=None, amdc=None)
        with mock.patch.object(mono, "compile_mono_kernel") as emit, mock.patch.object(mono, "prepare_experiment") as prepare:
            for mode in q.EXPERIMENTS:
                args.bm128_experiment = mode
                mono.run(args, None)
                name = f"dsv41_attn_mono_g1250_bm128_{mode}"
                emit.assert_called_with(None, None, name, None)
                self.assertEqual(mono.kernel_threads(name), 512)
                for bm in mono.VALID_BMS[:-1]:
                    self.assertEqual(mono.kernel_symbol(bm, mode=mode), mono.kernel_symbol(bm))
            prepare.assert_not_called()
        self.assertEqual(mono.kernel_threads(mono.kernel_symbol(128, "_w8")), 256)
        with mock.patch.object(sys, "stderr"):
            for extra in (["--suffix", "_w8"], ["--cluster-check-only"], ["--aid-reverse"]):
                with mock.patch.object(sys, "argv", ["mono", "--bm128-experiment", "s5", *extra]), self.assertRaises(SystemExit):
                    mono.main()

    def test_six_sync_gate(self):
        with mock.patch.object(mono, "run") as run, mock.patch.object(mono.tempfile, "TemporaryDirectory") as tmp:
            tmp.return_value.__enter__.return_value = "."
            gate = ["--min-persist-fraction", "0.5"]
            local = ["--bm128-experiment", "kcluster"]
            with mock.patch.object(sys, "argv", ["mono", *local, *gate]), mock.patch.object(sys, "stderr"), \
                    self.assertRaises(SystemExit) as error:
                mono.main()
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
            for flags, threshold in ((gate, 0.5), (local, 0.0)):
                with mock.patch.object(sys, "argv", ["mono", *flags]):
                    mono.main()
                self.assertEqual(run.call_args.args[0].min_persist_fraction, threshold)

    @mock.patch("builtins.print")
    def test_parity_uses_compiled_shape_not_active_rows(self, _output):
        args = SimpleNamespace(compile_only=False, verify_only=True, cluster_check_only=False, repo=None, amdc=None,
                               suffix="", bm128_experiment="kcluster", aid_profile=None, aid_reverse=False)
        metrics = dict.fromkeys(("h_out", "x_ffn", "gates_out", "win_kv", "mla"), {"cos": 1., "rel_l2": 0.})
        with mock.patch.object(mono, "check_cluster_launch"), mock.patch.object(mono, "compile_mono_kernel"), \
                mock.patch.object(mono, "build_shim_libs") as build, mock.patch.object(mono, "verify_bucket") as verify:
            build.return_value.mono_load_fn.return_value = 0
            verify.return_value = True, metrics
            mono.run(args, None)
        self.assertEqual(verify.call_count, 11)
        for call in verify.call_args_list:
            self.assertEqual(call.kwargs["threads"], 512)
            self.assertEqual(call.kwargs.get("experiment", mono.STOCK).mode, "kcluster" if call.args[2] == 128 else None)
        self.assertEqual([c.args[3] for c in verify.call_args_list if c.args[2] == 128], [128] * 4 + [97, 96])


if __name__ == "__main__":
    unittest.main()
