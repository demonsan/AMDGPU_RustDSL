"""Host-only unit tests of amdgpu_jit (no GPU, no toolchain): expression evaluation, kernarg packing, contract validation, path selection.

    python3 -m unittest discover -s python/tests -p 'test_unit.py'
"""
import importlib.util
import os
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amdgpu_jit._compile import Kernel  # noqa: E402
from amdgpu_jit._kernarg import ContractError, KernelInfo, eval_ext, fmt_ext, pack, pack_fast, scalars_to_ka, validate, validate_memo  # noqa: E402
from amdgpu_jit.ops import select_path  # noqa: E402


def info(spec=None):
    return KernelInfo({
        "schema": 1, "kernel": "toy", "symbol": "toy", "arch": "gfx950", "block": [256, 1, 1], "kernarg_size": 32, "kernarg_align": 8,
        "specialize": spec or {},
        "args": [{"name": "ptr_a", "offset": 0, "size": 8, "kind": "ptr", "specializable": False, "specialized": None},
                 {"name": "m", "offset": 8, "size": 4, "kind": "i32", "specializable": True, "specialized": (spec or {}).get("m")},
                 {"name": "k", "offset": 12, "size": 4, "kind": "u32", "specializable": True, "specialized": None},
                 {"name": "alpha", "offset": 16, "size": 4, "kind": "f32", "specializable": True, "specialized": None},
                 {"name": "_pad20", "offset": 20, "size": 12, "kind": "pad", "specializable": False, "specialized": None}],
        "contract": {"grid": [{"axis": 0, "ext": {"ceil_div": [{"ka": 8}, 256]}}],
                     "ka_is": [{"offset": 12, "ext": {"mul": [{"sym": "KT"}, {"c": 128}]}}],
                     "ka_range": [{"offset": 8, "lo": 1, "hi": None}], "ka_set": [],
                     "tensors": [{"arg": "ptr_a", "alloc_bytes": {"mul": [{"ka": 8}, {"ka": 12}]}, "logical_bytes": None}],
                     "syms": [{"name": "KT", "lo": 1, "hi": 64}]}})


class MonoHostTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "tools" / "mi450" / "g1250_fam_attn_mono.py"
        spec = importlib.util.spec_from_file_location("attn_mono", path)
        self.mono = importlib.util.module_from_spec(spec)
        # Import the launcher without requiring PyTorch or initializing a device.
        with mock.patch.dict(sys.modules, torch=mock.MagicMock()):
            spec.loader.exec_module(self.mono)

    def test_kernel_threads_contract(self):
        mono = self.mono
        mono.check_workspace_contract()
        with mock.patch.object(mono, "run"):
            for suffix in ("_w8", "", "_w8_stamps"):
                with mock.patch.object(sys, "argv", ["mono", "--compile-only", "--suffix", suffix]):
                    mono.main()
                self.assertEqual(mono.MONO_THREADS, 512)
                mono.check_kernel_threads_contract()

    def test_freq_sol_uses_fixed_calibration_clock(self):
        mono = self.mono
        # Keep the HBM floor dominant to isolate the cycle-domain overhead.
        sol_hbm_us = 100.0
        max_sclk_ghz, post_replay_sclk_ghz = 2.20, 1.92
        for sclk in (max_sclk_ghz, post_replay_sclk_ghz):
            expected = sol_hbm_us + mono.PERSIST_MODEL_US * 2.40 / sclk
            self.assertAlmostEqual(mono.compute_freq_aware_sol_us(128, sol_hbm_us, sclk), expected)
        # A runtime maximum must not be accepted as a calibration override.
        with self.assertRaises(TypeError):
            mono.compute_freq_aware_sol_us(128, sol_hbm_us, post_replay_sclk_ghz, max_sclk_ghz)

    def test_post_replay_clock_and_sync(self):
        mono = self.mono
        act = {"sync_ctr": mock.Mock(), "h_out": mock.Mock()}
        act["h_out"].abs().max().item.return_value = 1.0
        mono.build_activation_set = mock.Mock(return_value=act)
        mono.pack_mono_kernarg = mock.Mock(return_value=bytes(288))
        mono.check_sync = mock.Mock()
        mono.torch.zeros.return_value.data_ptr.return_value = 1
        mono.torch.cuda.Event.return_value.elapsed_time.return_value = 1.0  # ms
        mono.time = mock.Mock()
        mono.time.perf_counter.side_effect = [0.0, 0.001] * 10
        shim = mock.Mock()
        shim.mono_launch_cluster.return_value = 0
        shim.mono_sample_sclk_ghz.side_effect = [0, 7]

        def measure():
            mono.measure_cudagraph_cold_us(shim, None, 48, 36, [None] * 3, None, 6, n_replays=2, threads=256)

        measure()
        self.assertEqual(mono.torch.cuda.CUDAGraph.return_value.replay.call_count, 3 + 5 * 2 + 1)
        mono.check_sync.assert_called_with(act, (3 + 5 * 2 + 1) * 3)
        for call in shim.mono_launch_cluster.call_args_list:
            self.assertEqual(call.args[2], 256)
        with self.assertRaisesRegex(RuntimeError, "mono_sample_sclk_ghz failed: 7"):
            measure()


class T(unittest.TestCase):
    def test_eval(self):
        e = {"add": [{"ceil_div": [{"ka": 8}, 256]}, {"sub": [{"grid": 1}, {"sym": "X"}]}]}
        self.assertEqual(eval_ext(e, {8: 257}, (1, 7, 1), {"X": 2}), 2 + 5)
        self.assertEqual(eval_ext({"floor_div": [{"c": -7}, 2]}, {}, (1, 1, 1), {}), -4)
        self.assertIn("ceil", fmt_ext(e))

    def test_pack_and_validate(self):
        i = info()
        buf, ka = pack(i, {"ptr_a": 0x1000, "m": 512, "k": 256, "alpha": 0.5})
        self.assertEqual(len(buf), 32)
        self.assertEqual(struct.unpack_from("<QiIf", buf, 0), (0x1000, 512, 256, 0.5))
        validate(i, ka, (2, 1, 1), {"KT": 2}, {"ptr_a": 512 * 256})
        with self.assertRaises(ContractError):
            validate(i, ka, (3, 1, 1), {"KT": 2}, {"ptr_a": 512 * 256})  # grid
        with self.assertRaises(ContractError):
            validate(i, ka, (2, 1, 1), {"KT": 3}, {"ptr_a": 512 * 256})  # ka_is
        with self.assertRaises(ContractError):
            validate(i, ka, (2, 1, 1), {"KT": 2}, {"ptr_a": 100})  # tensor size
        with self.assertRaises(ContractError):
            validate(i, ka, (2, 1, 1), {"KT": 99}, {"ptr_a": 1 << 40})  # symbol range (and ka_is)

    def test_pack_fast_matches_pack(self):
        i = info()
        v = {"ptr_a": 0x1000, "m": 512, "k": 256, "alpha": 0.5}
        b1, ka = pack(i, v)
        b2, sc = pack_fast(i, v)
        self.assertEqual(b1, b2)
        self.assertEqual(scalars_to_ka(i, sc), ka)
        validate_memo(i, sc, (2, 1, 1), {"KT": 2}, {"ptr_a": 512 * 256})
        validate_memo(i, sc, (2, 1, 1), {"KT": 2}, {"ptr_a": 512 * 256})  # memo hit
        with self.assertRaises(ContractError):
            validate_memo(i, sc, (3, 1, 1), {"KT": 2}, {"ptr_a": 512 * 256})
        with self.assertRaises(ContractError):
            pack_fast(i, {"ptr_a": 1, "m": 1, "k": -1, "alpha": 1.0})
        with self.assertRaises(ContractError):
            pack_fast(info({"m": 512}), {"ptr_a": 1, "m": 256, "k": 1, "alpha": 1.0})

    def test_pack_errors(self):
        with self.assertRaises(ContractError):
            pack(info(), {"ptr_a": 1, "m": 1, "k": 1})  # missing alpha
        with self.assertRaises(ContractError):
            pack(info(), {"ptr_a": 1, "m": 1, "k": 1, "alpha": 1.0, "zz": 3})  # unknown
        with self.assertRaises(ContractError):
            pack(info({"m": 512}), {"ptr_a": 1, "m": 256, "k": 1, "alpha": 1.0})  # specialized mismatch
        with self.assertRaises(ContractError):
            pack(info(), {"ptr_a": 1, "m": 1, "k": -1, "alpha": 1.0})  # u32 range

    def test_select_path(self):
        self.assertEqual(select_path(4, 8, 2048, 2048), ("vs128", 0))
        self.assertEqual(select_path(1, 8, 8192, 8192)[0], "vs128")
        self.assertEqual(select_path(2, 8, 2048, 2048), ("vs128", 0))
        self.assertEqual(select_path(4, 8, 512, 512), ("t128", 0))
        self.assertEqual(select_path(1, 8, 1024, 1024), ("t128", 0))

    def test_cluster_kernel_refused_before_hip(self):
        d = info().raw.copy()
        d["cluster_dims"] = 16
        d["dynamic_cluster"] = False
        ki = KernelInfo(d)
        self.assertEqual(ki.cluster_dims, 16)
        self.assertFalse(ki.dynamic_cluster)
        k = Kernel.__new__(Kernel)
        k.info = ki
        k.func = 1  # invalid HIP pointer: would fail if _hip were ever called
        vals = {"ptr_a": 0x1000, "m": 512, "k": 256, "alpha": 0.5}
        for check in (True, False):
            with self.assertRaises(ContractError):
                k.launch(vals, (2, 1, 1), {"KT": 2}, {"ptr_a": 512 * 256}, check=check)
            with self.assertRaises(ContractError):
                k.prepare(vals, (2, 1, 1), {"KT": 2}, {"ptr_a": 512 * 256}, check=check)
        with self.assertRaises(ContractError):
            k.launch_raw(b"\x00" * 32, (2, 1, 1))
        self.assertEqual(select_path(1, 4, 8192, 8192), ("kvsplit", 2))
        self.assertEqual(select_path(1, 8, 2048, 2048), ("kvsplit", 4))


if __name__ == "__main__":
    unittest.main()
