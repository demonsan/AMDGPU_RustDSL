"""Host-only BM128 W16 hardware-route ABI, replay history and split pair tests."""

import ctypes
import importlib.util
import struct
import sys
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


path = Path(__file__).resolve().parents[2] / "tools/mi450/g1250_fam_attn_mono.py"
spec = importlib.util.spec_from_file_location("attn_mono", path)
mono = importlib.util.module_from_spec(spec)
with mock.patch.dict(sys.modules, torch=mock.MagicMock()):
    spec.loader.exec_module(mono)
q = mono.queue
READ = "    s_getreg_b32 s17, hwreg(24, 0, 6)\n"
TAGS = {0: 0x400, 1: 0x40C, 16: 0x487, 32: 0x506, 48: 0x585}
WEIGHT_CONTROLS = {"woa_w_hw": "woa_weight_map", "wqb_w_hw": "wqb_weight_map", "wob_w_hw": "wob_weight_map"}
JOINT_CONTROLS = {"joint_hw": "joint_slot", "joint_qy_hw": "joint_qy_slot"}
MAP_CONTROLS = {**WEIGHT_CONTROLS, "pv_hi_hw": "pv_hi_map", **JOINT_CONTROLS}


def history(last, *earlier):
    words = [TAGS[last]] + [0] * 64
    for v in (last, *earlier):
        words[1 + v] = TAGS[v]
    return words


def emitted(name, control=None, *, loads=None):
    if loads is None:
        loads = 27 if name.endswith("_joint_qy_hw") else 9
    asm = READ + "    tensor_load_to_lds s[0:3], s[4:11] scope:SCOPE_DEV\n" * loads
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
    if control is not None:
        scalars.append(control)
    for i, key in enumerate(scalars):
        dtype = "f32" if key == "sm_scale" else "i32"
        asm += (f'      - .name: "{key}"\n        .offset: {264 + 4 * i}\n        .size: 4\n'
                f'        .value_kind: by_value\n        .value_type: {dtype}\n')
    return asm + "amdhsa.target: amdgcn-amd-amdhsa--gfx1250\n.end_amdgpu_metadata\n"


class SymbolTests(unittest.TestCase):
    def compile(self, name, asm, stderr="", *, valid=False):
        with mock.patch.object(mono.subprocess, "run", return_value=SimpleNamespace(stdout=asm, stderr=stderr)) as run, \
                mock.patch.object(Path, "write_text") as write:
            if valid:
                mono.compile_mono_kernel(path.parent, "amdc", name, path.parent)
                write.assert_called_once_with(asm)
                self.assertEqual(run.call_count, 2)
            else:
                with self.assertRaises(ValueError):
                    mono.compile_mono_kernel(path.parent, "amdc", name, path.parent)
                write.assert_not_called()
                self.assertLessEqual(run.call_count, 1)

    def test_exact_symbols_and_assembly(self):
        for mode in q.HW_MODES:
            name = mono.kernel_symbol(128, mode=mode)
            self.assertEqual(name, "dsv41_attn_mono_g1250_bm128_" + mode)
            self.assertEqual(mono.kernel_threads(name), 512)
            control = {"aid_hw": "hw_placement", **MAP_CONTROLS}.get(mode)
            asm = emitted(name, control)
            self.compile(name, asm, valid=True)
            for other in (None, "hw_placement", *MAP_CONTROLS.values(), "aid_control", "aid_phases", "alias"):
                if other != control:
                    self.compile(name, emitted(name, other))
            for reserved in MAP_CONTROLS.values():
                for field in ("ptr0", "m_rows"):
                    self.compile(name, asm.replace(field, reserved))
            self.compile(name, asm, "sched: falling back to the unscheduled code")
            for bad in (name + "_reverse", name + "_w8", name.replace("128", "96"), "other_" + name):
                self.compile(bad, asm.replace(name, bad))
            for old, new in ((READ, ""), (READ, READ * 2), (READ, READ + READ.replace("24", "25")),
                             ("s17,", "v17,"), ("24, 0, 6", "24, 0, 7"), ("24, 0, 6", "24, 1, 6"),
                             (name + ".kd", "other.kd"), ("sm_scale", "hw_placement"), ("ptr0", "aid_control"),
                             ("ptr1", "aid_phases"),
                             ("ptr0", "ptr1"), ("offset: 280", "offset: 284"), ("SCOPE_DEV", "SCOPE_SE"),
                             ("vgpr_spill_count: 0", "vgpr_spill_count: 1"), ("vgpr_count: 256", "vgpr_count: 257"),
                             ("288", "284"), (READ, READ + "    s_memtime s[0:1]\n"), (READ, READ + "    ds_permute_b32\n")):
                with self.subTest(mode=mode, change=new):
                    self.compile(name, asm.replace(old, new, 1))
            if control is not None:
                arg = asm[asm.index(f'      - .name: "{control}"'):asm.index("amdhsa.target:")]
                for old, new in (("284", "280"), ("size: 4", "size: 8"), ("i32", "f32"),
                                 ("by_value", "global_buffer"), (arg, arg * 2)):
                    self.compile(name, asm.replace(arg, arg.replace(old, new)))

    def test_only_joint_qy_has_27_tdm_loads(self):
        for mode in (*q.EXPERIMENTS, *q.HW_MODES):
            name = mono.kernel_symbol(128, mode=mode)
            control = "aid_control" if mode in q.ROUTED else {"aid_hw": "hw_placement", **MAP_CONTROLS}.get(mode)
            expected = 27 if mode == "joint_qy_hw" else 9
            for count in (8, 9, 10, 26, 27, 28):
                asm = emitted(name, control, loads=count)
                if mode in q.EXPERIMENTS:
                    asm = asm.removeprefix(READ)
                with self.subTest(mode=mode, loads=count):
                    if count == expected:
                        mono._experiment_metadata(name, mode, asm, "")
                    else:
                        with self.assertRaisesRegex(ValueError, "unsafe TDM loads"):
                            mono._experiment_metadata(name, mode, asm, "")

    def test_static_modes_reject_map_alias(self):
        for mode in q.EXPERIMENTS:
            name = mono.kernel_symbol(128, mode=mode)
            control = "aid_control" if mode in q.ROUTED else None
            asm = emitted(name, control).removeprefix(READ)
            self.compile(name, asm, valid=True)
            for reserved in MAP_CONTROLS.values():
                self.compile(name, asm.replace("ptr0", reserved))
                self.compile(name, emitted(name, reserved).removeprefix(READ))

    def test_exact_projection_names(self):
        self.assertEqual(tuple(q.WEIGHT_MODES), tuple(WEIGHT_CONTROLS))
        for projection, mode in zip(("woa", "wqb", "wob"), WEIGHT_CONTROLS, strict=True):
            self.assertEqual(q.weight_mode(projection), mode)
            self.assertEqual(q.WEIGHT_MODES[mode].marker, "_" + WEIGHT_CONTROLS[mode])
            for alias in (projection, projection + "_hw", projection.upper() + "_w_hw", mode + "_local"):
                with self.assertRaises(ValueError):
                    mono.kernel_symbol(128, mode=alias)
                with self.assertRaises(ValueError):
                    q.launch_word(alias, weight_bits=0)
        for alias in (None, True, "", "wo_a", "wq_b", "wo_b", "WQB", "wob ", *WEIGHT_CONTROLS):
            with self.assertRaises(ValueError):
                q.weight_mode(alias)

    def test_split_only(self):
        self.assertEqual(q.JOINT_MODES, tuple(JOINT_CONTROLS))
        self.assertEqual(q.HW_MODES, ("route_hw", "aid_hw", *MAP_CONTROLS))
        self.assertEqual(q.EXPERIMENTS, ("route", "aid", "gl2", "aid_gl2", "s5", "aid_s5", "kcluster"))
        self.assertEqual(q.PLACED, ("aid", "aid_gl2", "aid_s5"))
        self.assertEqual(q.ROUTED, ("route", *q.PLACED))
        for mode in q.HW_MODES:
            with self.assertRaises(ValueError):
                q.route_key(mode)
            for bm, suffix, variant in ((96, "", mode), (128.0, "", mode), (128, "_w8", mode), (128, "_" + mode, None),
                                        (128, "", mode + "_reverse")):
                with self.assertRaises(ValueError):
                    mono.kernel_symbol(bm, suffix, variant)
            args = SimpleNamespace(bm128_experiment=mode, aid_profile=None, aid_reverse=False, compile_only=True)
            with self.assertRaises(ValueError):
                mono.prepare_experiment(args, None)
            with self.assertRaises(ValueError):
                mono.run(args, None)
            with mock.patch.object(sys, "argv", ["mono", "--bm128-experiment", mode]), \
                    mock.patch.object(sys, "stderr"), mock.patch.object(mono, "run") as run, self.assertRaises(SystemExit):
                mono.main()
            run.assert_not_called()


Device = namedtuple("Device", "type index")
DEVICE = Device("cuda", 0)


class Buffer:
    device = DEVICE
    dtype = mono.torch.uint8

    def __init__(self, ptr=None, nbytes=256):
        self.ptr = id(self) if ptr is None else ptr
        self.nbytes = nbytes

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return True


class ScatterBuffer(Buffer):
    """Record the scatter without allocating the backing bytes."""
    def __getitem__(self, key):
        return ScatterBuffer(self.ptr + key.start, key.stop - key.start)

    def numel(self):
        return self.nbytes

    def view(self, *shape):
        self.rows = mock.Mock()
        return self.rows

    def view_as(self, src):
        return self


def activation(hw):
    keys = ("h_in", "sub_prev", "pre_mix", "post_mix", "comb_mix", "cos_sin", "positions", "kv_pool",
            "kv_idx_p", "win_kv_init", "win_kv", "kv_idx_w", "swa_slots", "h_out", "x_ffn", "gates_out", "sync_ctr")
    act = {key: Buffer() for key in keys}
    scratch = mock.MagicMock(nbytes=90 << 20)
    scratch.data_ptr.return_value = id(scratch)
    act.update(_hw=hw, scratch=scratch, m_rows=128, kv_rows=4096, win_rows=512, max_pos=1024, sm_scale=.1)
    return act


def weights():
    return {key: Buffer() for key in mono.LAUNCH_WEIGHT_KEYS}


class LaunchTests(unittest.TestCase):
    def test_word_bounds_and_reverse_isolation(self):
        for w, a in ((-1, 0), (1 << 17, 0), (True, 1), (0, 8), (0, -1), (0, False), (None, 0), (1, None)):
            with self.assertRaises(ValueError):
                q.launch_word("aid_hw", None, w, a)
        for mode in (None, *q.EXPERIMENTS, "route_hw"):
            with self.assertRaises(ValueError):
                q.launch_word(mode, reverse=True)
        for reverse in (0, 1, None, "False"):
            with self.assertRaises(ValueError):
                q.launch_word("aid_hw", None, 0, 0, reverse=reverse)
        for mode in q.HW_MODES:
            with self.assertRaises(ValueError):
                q.launch_word(mode, (3, 0), 0, 0)
        self.assertEqual(q.launch_word("aid_hw", None, 0x1FFFF, 7, reverse=True), 0x1FFFFF)
        self.assertEqual(q.launch_word("aid", (2, 255), 1, 0), 0x2FF00001)

    def test_joint_record_field_widths_and_reverse(self):
        for qy in (False, True):
            masks = (0x1fffff, 0x1ffff, 0x1fffff, 0xffffffff, 0xff if qy else 7)
            mixed = (0x100012, 0x12345, 0xabcde, 0x81234567, 0xa5 if qy else 5)
            for fields in ((0,) * 5, masks, mixed):
                self.assertEqual(q.joint_record(*fields, qy=qy), (*fields, 0, 0, 0))
                inverted = tuple(v ^ mask for v, mask in zip(fields, masks))
                self.assertEqual(q.joint_record(*fields, reverse=True, qy=qy), (*inverted, 0, 0, 0))
            for i, mask in enumerate(masks):
                for value in (-1, mask + 1, True, False, 0., None):
                    fields = list(mixed)
                    fields[i] = value
                    with self.subTest(qy=qy, field=i, value=value), self.assertRaises(ValueError):
                        q.joint_record(*fields, qy=qy)
        for flag in ("reverse", "qy"):
            for value in (0, 1, None, "False"):
                with self.assertRaises(ValueError):
                    q.joint_record(0, 0, 0, 0, 0, **{flag: value})

    def test_joint_launch_word_is_only_a_slot(self):
        for mode in JOINT_CONTROLS:
            for slot in range(32):
                for reverse in (False, True):
                    self.assertEqual(q.launch_word(mode, joint_slot=slot, reverse=reverse), slot)
            for slot in (None, -1, 32, True, False, 1., "1"):
                with self.assertRaises(ValueError):
                    q.launch_word(mode, joint_slot=slot)
            for options in (dict(key=(3, 0)), dict(weight_bits=0), dict(scratch_bits=0),
                            dict(pv_identity=True), dict(pv_identity=0), dict(reverse=1), dict(reverse=None)):
                with self.assertRaises(ValueError):
                    q.launch_word(mode, joint_slot=0, **options)
        for mode in (None, *q.EXPERIMENTS, "route_hw", "aid_hw", *WEIGHT_CONTROLS, "pv_hi_hw"):
            with self.assertRaisesRegex(ValueError, "only joint placement"):
                q.launch_word(mode, joint_slot=0)

    def test_pv_launch_word_and_role_isolation(self):
        for bits in range(1 << 16):
            self.assertEqual(q.launch_word("pv_hi_hw", scratch_bits=bits), bits)
            self.assertEqual(q.launch_word("pv_hi_hw", scratch_bits=bits, reverse=True), bits ^ 0xffff)
            self.assertEqual(q.launch_word("pv_hi_hw", scratch_bits=bits, pv_identity=True), bits | 0x10000)
        for bits in (None, -1, 65536, 0x1ffff, True, False, 0.0):
            with self.assertRaises(ValueError):
                q.launch_word("pv_hi_hw", scratch_bits=bits)
        for options in (dict(key=(3, 0)), dict(weight_bits=0), dict(weight_bits=False),
                        dict(reverse=True, pv_identity=True),
                        *({flag: bad} for flag in ("reverse", "pv_identity") for bad in (0, 1, None, "False"))):
            with self.assertRaises(ValueError):
                q.launch_word("pv_hi_hw", scratch_bits=0, **options)
        for mode, args in ((None, ()), ("route_hw", ()), ("aid_hw", (None, 0, 0)), ("aid", ((3, 0), 0, 0)),
                           *((mode, (None, 0)) for mode in WEIGHT_CONTROLS)):
            with self.assertRaises(ValueError):
                q.launch_word(mode, *args, pv_identity=True)

    def test_weight_only_bounds_and_complementary_granules(self):
        for mode in WEIGHT_CONTROLS:
            with self.subTest(mode=mode):
                woa = mode == "woa_w_hw"
                mask = 0x1FFFF if woa else 0x1FFFFF
                for bits in (None, -1, mask + 1, (mask + 1) << 3, True, False, 0.0):
                    with self.assertRaises(ValueError):
                        q.launch_word(mode, weight_bits=bits, reverse=True)
                for scratch in (0, 1, False):
                    with self.assertRaises(ValueError):
                        q.launch_word(mode, None, 0, scratch)
                with self.assertRaises(ValueError):
                    q.launch_word(mode, (3, 0), 0, None)
                for reverse in (0, 1, None, "False"):
                    with self.assertRaises(ValueError):
                        q.launch_word(mode, weight_bits=0, reverse=reverse)
                for bits in (0, 1, (mask + 1) >> 1, mask & 0x155555, mask):
                    local = q.launch_word(mode, weight_bits=bits)
                    remote = q.launch_word(mode, weight_bits=bits, reverse=True)
                    self.assertEqual((local, remote), (bits, bits ^ mask))
                    for kind in (("W", "SW") if woa else ("B_W", "B_SW")):
                        self.assertEqual(q.granule_indices(kind, remote), [i ^ 1 for i in q.granule_indices(kind, local)])

    def test_b_granule_domains_and_page_bits(self):
        self.assertEqual((q.PAGE, q.GRANULE), (2 << 20, 16384))
        for bits in (0, *(1 << i for i in range(21)), 0x1FFFFF):
            w = q.granule_indices("B_W", bits)
            self.assertEqual(sorted(w), list(range(2560)))
            # 1280 units per domain, not a power-of-two split. SW uses only bit 20.
            self.assertEqual(w, [2 * u + ((d ^ (bits >> (u >> 6)) ^ (u >> 2) ^ (u >> 5)) & 1)
                                 for d in range(2) for u in range(1280)])
            self.assertEqual(q.granule_indices("B_SW", bits), [1, 3, 0, 2] if bits >> 20 else [0, 2, 1, 3])

    def test_build_tracks_hw_workspace(self):
        with mock.patch.object(mono, "torch") as torch:
            data = mock.Mock()
            data.zero_.return_value = data
            scratch = mono.PageStore(data, 3)
            for exp in (mono.STOCK, mono.Experiment("route_hw"), mono.Experiment("aid_hw", scratch=scratch),
                        *(mono.Experiment(mode, reverse=True) for mode in WEIGHT_CONTROLS)):
                act = mono.build_activation_set(None, 128, 1, experiment=exp)
                self.assertIs(act["_hw"], exp is not mono.STOCK)
                self.assertIs(act["_aid_scratch"], exp.scratch)
                self.assertIs(act["scratch"], data if exp.scratch else torch.zeros.return_value)
                if exp.mode in WEIGHT_CONTROLS:
                    with self.assertRaises(ValueError):
                        mono.build_activation_set(None, 128, 1, experiment=exp._replace(scratch=scratch))
                if exp.mode in q.HW_MODES:
                    with self.assertRaises(ValueError):
                        mono.build_activation_set(None, 96, 1, experiment=exp)
                    with self.assertRaises(ValueError):
                        mono.verify_bucket(None, None, 128, 1, None, threads=256, experiment=exp)
            data.zero_.assert_called_once_with()

    def test_route_padding_and_workspace_role(self):
        act, wt = activation(True), weights()
        route = mono.Experiment("route_hw")
        buf = mono.pack_mono_kernarg(act, wt, 128, experiment=route)
        self.assertEqual((len(buf), buf[284:]), (288, bytes(4)))
        for exp in (mono.STOCK, route._replace(key=(3, 0)), route._replace(reverse=True), route._replace(weights=(object(),))):
            with self.assertRaises(ValueError):
                mono.pack_mono_kernarg(act, wt, 128, experiment=exp)
        act["_hw"] = False
        self.assertEqual(mono.pack_mono_kernarg(act, wt, 128), buf)
        with self.assertRaises(ValueError):
            mono.pack_mono_kernarg(act, wt, 128, experiment=route)

    def test_joint_storage_is_exclusive_and_qy_is_static_only(self):
        scratch = mono.JointScratch(Buffer(q.PAGE, 90 << 20), 0x80000001, 5, q.PAGE)
        stores = tuple(mono.PageStore(Buffer((64 + i * 32) * q.PAGE, pages * q.PAGE), i)
                       for i, pages in enumerate((21, 17, 21)))
        rotation = mono.JointRotation(0, *stores, q.joint_record(0, 1, 2, scratch.arena_bits, scratch.aux_bits))
        wt = weights()
        for mode in (None, *q.EXPERIMENTS, "route_hw", "aid_hw", *WEIGHT_CONTROLS, "pv_hi_hw"):
            exp = mono.Experiment(mode, scratch=scratch)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                mono.build_activation_set(DEVICE, 128, 128, experiment=exp)
            act = activation(mode in q.HW_MODES)
            act.update(_kcluster=mode == "kcluster", scratch=scratch.data, _aid_scratch=scratch)
            with self.assertRaises(ValueError):
                mono.pack_mono_kernarg(act, wt, 128, experiment=exp)
            act["_aid_scratch"] = None
            with self.assertRaisesRegex(ValueError, "joint placement requires"):
                mono.pack_mono_kernarg(act, dict(wt, _joint_rotation=rotation), 128, experiment=mono.Experiment(mode))
        exp = mono.Experiment("joint_qy_hw", scratch=scratch._replace(qy=True, aux_bits=0xf5), weights=stores)
        with self.assertRaisesRegex(ValueError, "static verification only"):
            mono.verify_bucket(None, 1, 128, 128, DEVICE, experiment=exp)
        with self.assertRaisesRegex(ValueError, "static verification only"):
            mono._ColdGraph(None, 1, 128, 128, [wt], DEVICE, 8, threads=512, experiment=exp)

    def test_joint_mla_inverse_gathers_with_aux_phases(self):
        for qy, aux in ((False, 5), (True, 0xe5)):
            for reverse, bits in ((False, 5), (True, 5 ^ 7)):
                data, a, sa = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
                data.__getitem__.side_effect = [a, sa]
                store = mono.JointScratch(data, 0x81234567, aux, q.PAGE, qy=qy)
                act = dict(scratch=data, _aid_scratch=store, _joint_reverse=reverse)
                with mock.patch.object(mono, "granule_index", side_effect=lambda k, p, d: q.granule_indices(k, p)), \
                        mock.patch.object(mono, "e8m0_to_f32", side_effect=RuntimeError("stop at dequant")), \
                        self.assertRaisesRegex(RuntimeError, "stop at dequant"):
                    mono.mla_error(act, {}, 128, 128)
                self.assertEqual(data.__getitem__.call_args_list, [mock.call(slice(80 << 20, 84 << 20)),
                                 mock.call(slice(84 << 20, (84 << 20) + (128 << 10)))])
                for view, kind in ((a, "A"), (sa, "SA")):
                    view.view.assert_called_once_with(-1, q.GRANULE)
                    view.view.return_value.index_select.assert_called_once_with(0, q.granule_indices(kind, bits << 17))

    def test_pv_bound_workspace_and_original_weights(self):
        base, size = 64 * q.PAGE, 90 << 20
        data = Buffer(base, size)
        store = mono.PvStore(data, 0x8123, base)
        exp = mono.Experiment("pv_hi_hw", scratch=store)
        act, wt = activation(True), weights()
        act.update(scratch=data, _aid_scratch=store)

        def pack(variant=exp):
            return mono.pack_mono_kernarg(act, wt, 128, experiment=variant)

        with mock.patch.dict(act, _aid_scratch=None):
            linear = pack(mono.Experiment("route_hw"))
        self.assertEqual(struct.unpack_from("<Q", linear, 31 * 8)[0], base)
        for variant, word in ((exp, 0x8123), (exp._replace(reverse=True), 0x7edc), (exp._replace(pv_identity=True), 0x18123)):
            self.assertEqual(pack(variant), linear[:284] + struct.pack("<I", word))
            self.assertEqual(store.bits, 0x8123)
        for bad in (exp._replace(scratch=store._replace()), exp._replace(weights=(store,)), exp._replace(key=(3, 0)),
                    exp._replace(mode="route_hw"), exp._replace(mode="aid_hw"), exp._replace(reverse=1),
                    exp._replace(pv_identity=0), exp._replace(reverse=True, pv_identity=True)):
            with self.assertRaises(ValueError):
                pack(bad)
        for bad in (None, mono.PageStore(data, 3), store._replace(base=base + q.PAGE), store._replace(bits=True),
                    store._replace(bits=65536)):
            with mock.patch.dict(act, _aid_scratch=bad), self.assertRaises(ValueError):
                pack(exp._replace(scratch=bad))
        for patch in (dict(scratch=Buffer(base, size)), dict(_hw=False)):
            with mock.patch.dict(act, patch), self.assertRaises(ValueError):
                pack()
        for marker in ("_aid_weights", *("_" + name for name in WEIGHT_CONTROLS.values())):
            with mock.patch.dict(wt, {marker: None if marker == "_aid_weights" else 0}), self.assertRaises(ValueError):
                pack()
        for ptr in (0, base + 1, (1 << 64) - q.PAGE):
            bad = store._replace(base=ptr)
            with mock.patch.object(data, "ptr", ptr), mock.patch.dict(act, _aid_scratch=bad), self.assertRaises(ValueError):
                pack(exp._replace(scratch=bad))
        for attr, value in (("ptr", base + q.PAGE), ("nbytes", size - 1), ("nbytes", size + 1), ("dtype", object()),
                            ("device", Device("cuda", 1)), ("is_contiguous", lambda: False)):
            with mock.patch.object(data, attr, value), self.assertRaises(ValueError):
                pack()
        for tensors, key in ((act, "win_kv"), (wt, "wo_b_s")):
            for ptr in (base - 255, base + size - 1):
                with mock.patch.dict(tensors, {key: Buffer(ptr)}), self.assertRaisesRegex(ValueError, "overlaps " + key):
                    pack()
            for ptr in (base - 256, base + size):
                with mock.patch.dict(tensors, {key: Buffer(ptr)}):
                    pack()
            for attr, value in (("ptr", 0), ("ptr", (1 << 64) - 1), ("nbytes", 0), ("device", Device("cuda", 1)),
                                ("is_contiguous", lambda: False)):
                with mock.patch.object(tensors[key], attr, value), self.assertRaisesRegex(ValueError, "invalid PV launch"):
                    pack()

    def test_pv_activation_and_verifier_require_pv_store(self):
        data = Buffer(q.PAGE, 90 << 20)
        data.zero_ = mock.Mock()
        store = mono.PvStore(data, 3, q.PAGE)
        exp = mono.Experiment("pv_hi_hw", scratch=store)
        with mock.patch.object(mono, "torch", mock.MagicMock(uint8=data.dtype)):
            act = mono.build_activation_set(DEVICE, 128, 1, experiment=exp)
            self.assertIs(act["_hw"], True)
            self.assertIs(act["_aid_scratch"], store)
            self.assertIs(act["scratch"], data)
            data.zero_.assert_called_once_with()
            for bad in (exp._replace(scratch=None), exp._replace(scratch=mono.PageStore(data, 3)),
                        exp._replace(mode="aid_hw"), exp._replace(weights=(store,)), exp._replace(reverse=0),
                        mono.Experiment("route_hw", pv_identity=True)):
                with self.assertRaises(ValueError):
                    mono.build_activation_set(DEVICE, 128, 1, experiment=bad)
                with self.assertRaises(ValueError):
                    mono.verify_bucket(None, None, 128, 128, DEVICE, experiment=bad)
            with self.assertRaises(ValueError):
                mono.build_activation_set(DEVICE, 96, 1, experiment=exp)
            with self.assertRaises(ValueError):
                mono.verify_bucket(None, None, 128, 128, DEVICE, threads=256, experiment=exp)

    def test_pv_mla_error_keeps_grouped_a_and_sa_linear(self):
        for placed in (False, True):
            data, a, sa = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
            data.__getitem__.side_effect = [a, sa]
            store = mono.PageStore(data, 3) if placed else mono.PvStore(data, 3, q.PAGE)
            with mock.patch.object(mono, "granule_index") as index, \
                    mock.patch.object(mono, "e8m0_to_f32", side_effect=RuntimeError("stop at dequant")), \
                    self.assertRaisesRegex(RuntimeError, "stop at dequant"):
                mono.mla_error(dict(scratch=data, _aid_scratch=store), {}, 128, 128)
            self.assertEqual(data.__getitem__.call_args_list, [mock.call(slice(80 << 20, 84 << 20)),
                             mock.call(slice(84 << 20, (84 << 20) + (128 << 10)))])
            if placed:
                self.assertEqual(index.call_args_list, [mock.call(k, 3 << 17, data.device) for k in ("A", "SA")])
            else:
                index.assert_not_called()
                a.view.assert_called_once_with(mono.torch.float8_e4m3fn)
                sa.view.assert_called_once_with(8, 128, 128)

    def test_weight_only_scatter_matches_launch_and_verification(self):
        store = mono.PageStore(ScatterBuffer(64 * q.PAGE, 17 * q.PAGE), 0x10001)
        act, original = activation(True), weights()
        original["wo_a_w"] = ScatterBuffer(nbytes=16 * q.PAGE)
        original["wo_a_s"] = ScatterBuffer(nbytes=32768)
        original["wo_a_w"].shape = (8, 64, 256, 16, 16)
        original["wo_a_s"].shape = (8, 32, 128)
        for reverse in (None, False, True):
            expected = 0x0FFFE if reverse else 0x10001
            with mock.patch.object(mono, "granule_index", side_effect=lambda k, p, d: q.granule_indices(k, p)), \
                    mock.patch.object(mono.torch, "equal", return_value=True):
                placed = mono.place_weights(original, store, weight_only_reverse=reverse)
            self.assertIs(placed["_aid_weights"], store)
            self.assertEqual(store.bits, 0x10001)
            self.assertNotIn("_aid_weights", original)
            self.assertNotIn("_woa_weight_map", original)
            self.assertIs(placed["wo_b_w"], original["wo_b_w"])
            for key, kind in (("wo_a_w", "W"), ("wo_a_s", "SW")):
                placed[key].rows.index_copy_.assert_called_once_with(0, q.granule_indices(kind, expected), original[key].rows)
            if reverse is None:
                self.assertNotIn("_woa_weight_map", placed)
                continue
            exp = mono.Experiment("woa_w_hw", weights=(store,), reverse=reverse)
            self.assertEqual(placed["_woa_weight_map"], expected)
            packed = mono.pack_mono_kernarg(act, placed, 128, experiment=exp)
            self.assertEqual((len(packed), packed[284:]), (288, struct.pack("<I", expected)))
            self.assertEqual(struct.unpack_from("<QQ", packed, 21 * 8), (64 * q.PAGE, 80 * q.PAGE))
            self.check_verification_scatter(exp, original, placed)

    def check_verification_scatter(self, exp, original, placed, **options):
        with mock.patch.object(mono, "build_weight_set", return_value=original), \
                mock.patch.object(mono, "place_weights", return_value=placed) as scatter, \
                mock.patch.object(mono, "build_activation_set", side_effect=RuntimeError("stop before launch")), \
                self.assertRaisesRegex(RuntimeError, "stop before launch"):
            mono.verify_bucket(None, None, 128, 128, DEVICE, experiment=exp)
        scatter.assert_called_once_with(original, exp.weights[0], weight_only_reverse=exp.reverse, **options)

    def test_weight_only_owner_direction_and_layout_guards(self):
        for mode, prefix, pages, scale_size in (("woa_w_hw", "wo_a", 17, 32768), ("wqb_w_hw", "wq_b", 21, 65536),
                                                ("wob_w_hw", "wo_b", 21, 65536)):
            with self.subTest(mode=mode):
                self.check_weight_binding(mode, prefix, pages, scale_size)

    def check_weight_binding(self, mode, prefix, pages, scale_size):
        base = 64 * q.PAGE
        store = mono.PageStore(Buffer(base, pages * q.PAGE), 0)
        exp = mono.Experiment(mode, weights=(store,))
        act = activation(True)
        marker = "_" + WEIGHT_CONTROLS[mode]
        w, sw = prefix + "_w", prefix + "_s"
        size = (pages - 1) * q.PAGE
        wt = dict(weights(), _aid_weights=store)
        wt.update({marker: 0, w: Buffer(base, size), sw: Buffer(base + size, scale_size)})

        def pack(variant=exp):
            return mono.pack_mono_kernarg(act, wt, 128, experiment=variant)

        self.assertEqual(pack()[284:], bytes(4))
        for bad in (exp._replace(weights=()), exp._replace(weights=(store._replace(),)), exp._replace(reverse=True),
                    exp._replace(key=(3, 0)), exp._replace(reverse=0), mono.Experiment("route_hw")):
            with self.assertRaises(ValueError):
                pack(bad)
        for key in (marker, "_aid_weights", w, sw):
            with mock.patch.dict(wt):
                del wt[key]
                with self.assertRaises(ValueError):
                    pack()
                with self.assertRaisesRegex(ValueError, "already placed"):
                    mono.place_weights(wt, store)
        for value in (None, False, 0.0, 1, (1 << pages) - 1):
            with mock.patch.dict(wt, {marker: value}), self.assertRaises(ValueError):
                pack()
        for other, control in WEIGHT_CONTROLS.items():
            if other == mode:
                continue
            with mock.patch.dict(wt, {"_" + control: 0}):
                with self.assertRaises(ValueError):
                    pack()  # Two valid markers are still ambiguous.
                del wt[marker]
                with self.assertRaises(ValueError):
                    pack()
                with self.assertRaises(ValueError):
                    pack(exp._replace(mode=other))  # Relabelling cannot relocate the two pointers.
        if pages == 21:
            for reverse in (False, True):
                self.check_verification_scatter(exp._replace(reverse=reverse), weights(), wt, projection=mode[:3])
            with mock.patch.object(store.data, "nbytes", 17 * q.PAGE), self.assertRaises(ValueError):
                pack()
            with mock.patch.object(wt[sw], "nbytes", 40960), self.assertRaises(ValueError):
                pack()
            other = "wo_b_w" if prefix == "wq_b" else "wq_b_w"
            with mock.patch.dict(wt, {other: Buffer(base + 21 * q.PAGE - 1)}), self.assertRaises(ValueError):
                pack()
        for view in (store.data, wt[w], wt[sw]):
            for attr, bad in (("ptr", view.ptr + 1), ("ptr", base + q.PAGE), ("nbytes", view.nbytes - 1),
                              ("is_contiguous", lambda: False), ("dtype", object()), ("device", Device("cuda", 1))):
                with mock.patch.object(view, attr, bad), self.assertRaises(ValueError):
                    pack()
        with mock.patch.dict(act, scratch=Buffer(base, 90 << 20)), self.assertRaises(ValueError):
            pack()
        with mock.patch.dict(act, _hw=False), self.assertRaises(ValueError):
            pack()
        scratch = mono.PageStore(Buffer(q.PAGE, 90 << 20), 0)
        with mock.patch.dict(act, scratch=scratch.data, _aid_scratch=scratch):
            for bad in (exp._replace(scratch=scratch), exp._replace(mode="aid_hw", scratch=scratch)):
                with self.assertRaises(ValueError):
                    pack(bad)
            with mock.patch.dict(act, _hw=False), self.assertRaises(ValueError):
                pack(exp._replace(mode="aid", key=(3, 0), scratch=scratch))
        with mock.patch.dict(wt):
            del wt["_aid_weights"]  # Marker alone is never a linear set, even for map zero.
            for variant in (mono.STOCK, mono.Experiment("route_hw")):
                with mock.patch.dict(act, _hw=variant.mode is not None), self.assertRaises(ValueError):
                    pack(variant)
            with self.assertRaises(ValueError):
                mono._validate_pair_weights([wt] + [weights() for _ in range(15)], DEVICE)

    def test_per_rotation_and_store_identity(self):
        act, wt = activation(True), weights()
        scratch = mono.PageStore(Buffer(q.PAGE, 90 << 20), 5)
        stores = tuple(mono.PageStore(Buffer((64 + 17 * i) * q.PAGE, 17 * q.PAGE), bits)
                       for i, bits in enumerate((2, 0x10001)))
        act.update(scratch=scratch.data, _aid_scratch=scratch)
        exp = mono.Experiment("aid_hw", scratch=scratch, weights=stores)

        def pack(variant):
            return mono.pack_mono_kernarg(act, wt, 128, experiment=variant)

        with self.assertRaises(ValueError):
            pack(exp)
        for store in stores:
            base = store.data.ptr
            wt.update(_aid_weights=store, wo_a_w=Buffer(base, 16 * q.PAGE), wo_a_s=Buffer(base + 16 * q.PAGE, 32768))
            forward, reverse = pack(exp), pack(exp._replace(reverse=True))
            self.assertEqual(len(forward), 288)
            self.assertEqual(forward[:284], reverse[:284])
            self.assertEqual(struct.unpack_from("<I", forward, 284)[0], store.bits | (5 << 17))
            self.assertEqual(struct.unpack_from("<I", reverse, 284)[0], store.bits | (5 << 17) | (1 << 20))
        for bad in (exp._replace(weights=(store._replace(),)), exp._replace(scratch=scratch._replace()),
                    exp._replace(key=(2, 3)), exp._replace(reverse=1)):
            with self.assertRaises(ValueError):
                pack(bad)
        with mock.patch.dict(wt, _aid_weights=stores[0]), self.assertRaises(ValueError):
            pack(exp)
        with mock.patch.dict(act, scratch=Buffer(q.PAGE, 90 << 20)), self.assertRaises(ValueError):
            pack(exp)
        for view in (scratch.data, store.data, wt["wo_a_w"], wt["wo_a_s"]):
            with mock.patch.object(view, "nbytes", view.nbytes - 1), self.assertRaises(ValueError):
                pack(exp)


class WeightBankTests(unittest.TestCase):
    def test_prepare_both_banks_between_retired_graphs(self):
        acts = [activation(True), activation(True)]
        for act in acts:
            act["win_kv"].copy_ = mock.Mock()
            for key in ("sync_ctr", "h_out", "x_ffn", "gates_out"):
                act[key].zero_ = mock.Mock()
        original = [weights(), weights()]
        roles = {label: (1, mono.Experiment("woa_w_hw", reverse=label == "B"), original) for label in "AB"}
        banks = [tuple(mono.PageStore(Buffer((64 + 34 * i + 17 * j) * q.PAGE, 17 * q.PAGE), i + j)
                       for j in range(2)) for i in range(2)]
        trace = []

        def prepare(labels):
            trace.append(labels)
            prepared = {}
            for label, bank in zip(labels, banks):
                fn, exp, sets = roles[label]
                placed = []
                for wt, store in zip(sets, bank):
                    base = store.data.ptr
                    placed.append(dict(wt, _aid_weights=store, _woa_weight_map=store.bits ^ (0x1FFFF if exp.reverse else 0),
                                       wo_a_w=Buffer(base, 16 * q.PAGE), wo_a_s=Buffer(base + 16 * q.PAGE, 32768)))
                prepared[label] = (fn, exp._replace(weights=bank), placed)
            return prepared

        def capture(shim, fn, bm, rows, sets, device, seq, *, threads, experiment, act):
            self.assertIs(experiment.weights, banks[0 if act is acts[0] else 1])
            for wt in sets:
                mono.pack_mono_kernarg(act, wt, bm, experiment=experiment)
            trace.append("B" if experiment.reverse else "A")
            leg = mock.Mock(act=act, timed_hw=(TAGS[16], (1, 16)))
            leg.time_block.return_value = (100, 100)
            leg.post_replay_clock.return_value = (2, 2.4)
            leg.graph.reset.side_effect = lambda: trace.append("reset")
            return leg

        with mock.patch.object(mono, "_cold_activation_set", side_effect=acts), \
                mock.patch.object(mono, "_ColdGraph", side_effect=capture), \
                mock.patch.object(mono.torch.cuda, "synchronize", side_effect=lambda: trace.append("sync")):
            report = mono._cross_pair(None, roles, DEVICE, 8, n_pairs=4, comparison="local_vs_remote", prepare_phase=prepare)
        self.assertEqual(trace, ["sync", "AB", "sync", "A", "B", "sync", "reset", "reset",
                                 "sync", "BA", "sync", "B", "A", "sync", "reset", "reset"])
        self.assertEqual((report["comparison"], report["rotations"]), ("local_vs_remote", 2))
        for label in "AB":
            self.assertIs(report[label]["reverse"], label == "B")
            self.assertEqual(report[label]["kernel"], mono.kernel_symbol(128, mode="woa_w_hw"))
            for pair in report["pairs"]:
                self.assertEqual(pair[label]["hw_last_timed_tag"], TAGS[16])
                self.assertEqual(pair[label]["hw_cumulative_seen_keys"], (1, 16))

    def test_phase_cannot_reassign_roles(self):
        exp, sets = mono.Experiment("woa_w_hw"), [weights(), weights()]
        roles = {"A": (1, mono.Experiment("route_hw"), sets), "B": (2, exp, sets)}
        with mock.patch.object(mono, "_cold_activation_set", side_effect=lambda *args: activation(True)) as build, \
                mock.patch.object(mono, "_ColdGraph") as capture:
            hook = mock.Mock()
            with self.assertRaises(ValueError):
                mono._cross_pair(None, roles, DEVICE, 8, scratch_stores=(), prepare_phase=hook)
            build.assert_not_called()
            hook.assert_not_called()
            for binding in ((1, exp, sets), (2, exp._replace(mode="route_hw"), sets), (2, exp._replace(reverse=True), sets),
                            (2, exp._replace(reverse=0), sets), (2, exp._replace(scratch=object()), sets),
                            (2, exp._replace(key=(3, 0)), sets), (2, exp, sets[:1])):
                hook.return_value = dict(roles, B=binding)
                with self.assertRaises(ValueError):
                    mono._cross_pair(None, roles, DEVICE, 8, prepare_phase=hook)
            hook.return_value = {"A": roles["A"]}
            with self.assertRaises(ValueError):
                mono._cross_pair(None, roles, DEVICE, 8, prepare_phase=hook)
            capture.assert_not_called()


class HistoryTests(unittest.TestCase):
    def test_all_slots_including_sticky_unknown(self):
        for v in range(64):
            with self.subTest(v=v):
                tag = TAGS.get(v, 0x400 + 8 * v)
                words = [0] * 65
                words[0] = words[1 + v] = tag
                if v in TAGS:
                    self.assertEqual(q.validate_hw_history(words), (tag, (v,)))
                    words[1 + v] ^= 1
                with self.assertRaises(RuntimeError):
                    q.validate_hw_history(words)
                # A later known queue overwrites word zero, not the earlier slot.
                last = 16 if v == 1 else 1
                words[0] = words[1 + last] = TAGS[last]
                with self.assertRaises(RuntimeError):
                    q.validate_hw_history(words)
        self.assertEqual(q.validate_hw_history(history(32, 48, 1, 0, 16)), (TAGS[32], (0, 1, 16, 32, 48)))

    def test_empty_missing_mismatched_and_corrupt(self):
        for bad in ([0] * 65, [TAGS[1]] + [0] * 64, history(1)[:-1], history(1) + [0],
                    *([tag] + history(1)[1:] for tag in (0, TAGS[16], float(TAGS[1]), -1))):
            with self.assertRaises(RuntimeError):
                q.validate_hw_history(bad)
        words = history(1)
        words[17] = TAGS[1]
        with self.assertRaises(RuntimeError):
            q.validate_hw_history(words)

    def test_tickets_first(self):
        act = activation(True)
        act["sync_ctr"].tolist = mock.Mock(return_value=[0] * 64)
        with self.assertRaisesRegex(RuntimeError, "barrier counts"):
            mono.check_sync(act, 1)
        act["scratch"].__getitem__.assert_not_called()
        act["sync_ctr"].tolist.return_value = [16, 0] * 4 + [8, 8] * 3 + [16, 0] * 2 + [0] * 46
        words = history(1)
        words[64] = 0x400 + 8 * 63
        act["scratch"].__getitem__.return_value.view.return_value.tolist.return_value = words
        with self.assertRaisesRegex(RuntimeError, "discard batch"):
            mono.check_sync(act, 1)

    def test_pair_checks_both_roles_and_snapshots_before_proxy(self):
        acts = [activation(False), activation(True)]
        tickets = [16, 0] * 4 + [8, 8] * 3 + [16, 0] * 2
        for act in acts:
            act["win_kv"].copy_ = mock.Mock()
            for key in ("sync_ctr", "h_out", "x_ffn", "gates_out"):
                act[key].zero_ = mock.Mock()
            act["h_out"].abs = mock.Mock()
            act["h_out"].abs().max().item.return_value = 1.0
            act["sync_ctr"].tolist = mock.Mock(side_effect=[[n * t for t in tickets] + [0] * 46
                                                          for n in (2, 48, 64, 80, 96, 112)] * 2)
            act["scratch"].__getitem__.return_value.view.return_value.tolist.side_effect = [
                history(1), history(1), history(16, 1), history(32, 16, 1), history(48, 32, 16, 1), history(1, 16, 32, 48)]

        def clock(stream, buf, sclk, maximum):
            ctypes.cast(sclk, ctypes.POINTER(ctypes.c_double))[0] = 2.0
            ctypes.cast(maximum, ctypes.POINTER(ctypes.c_double))[0] = 2.4
            return 0

        shim = mock.Mock()
        shim.mono_launch_cluster.return_value = 0
        shim.mono_sample_sclk_ghz.side_effect = clock
        torch = mock.MagicMock(Tensor=Buffer, device=Device)
        torch.cuda.current_device.return_value = 0
        torch.cuda.Event.return_value.elapsed_time.return_value = 1.0
        torch.zeros.return_value.data_ptr.return_value = 1
        args = (shim, 1, 2, [weights() for _ in range(16)], DEVICE, 4)
        with mock.patch.object(mono, "torch", torch), mock.patch.object(mono, "time") as timer, \
                mock.patch.object(mono, "build_activation_set", side_effect=acts) as build:
            timer.perf_counter.side_effect = [0, .001] * 8
            for bad in (mono.Experiment("aid_hw"), *(mono.Experiment(mode) for mode in MAP_CONTROLS),
                        mono.Experiment("route_hw", (3, 0)),
                        mono.Experiment("route_hw", reverse=True)):
                with self.assertRaises(ValueError):
                    mono.measure_bm128_pair(*args, experiment=bad)
            build.assert_not_called()
            report = mono.measure_bm128_pair(*args, experiment=mono.Experiment("route_hw"), n_pairs=4, n_replays=1)
        self.assertEqual([a["_hw"] for a in acts], [True, False])
        self.assertEqual([p["B"]["endpoint"] for p in report["pairs"]], ["Y", "Y", "X", "X"])
        for i, pair in enumerate(report["pairs"]):
            self.assertNotIn("hw_last_timed_tag", pair["A"])
            self.assertNotIn("hw_cumulative_seen_keys", pair["A"])
            self.assertEqual(pair["B"]["hw_last_timed_tag"], TAGS[48 if i % 2 else 16])
            self.assertEqual(pair["B"]["hw_cumulative_seen_keys"], (1, 16, 32, 48) if i % 2 else (1, 16))
        start = (90 << 20) - 512
        for act in acts:
            scratch = act["scratch"]
            scratch.zero_.assert_called_once_with()
            self.assertEqual(scratch.__getitem__.call_args_list, [mock.call(slice(start, start + 260))] * 6)
            self.assertEqual(scratch.__getitem__.return_value.view.call_args_list, [mock.call(torch.int32)] * 6)


if __name__ == "__main__":
    unittest.main()
