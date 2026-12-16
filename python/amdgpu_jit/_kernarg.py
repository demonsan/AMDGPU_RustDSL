"""Kernarg packing and host-contract validation from the ``amdc jit-info`` JSON (schema 1, docs/python-jit.md).

The JSON lists every byte of the kernarg segment (``args``, padding included) and the host contract the GPU-semantics verifier proved the
kernel against (launch grid, kernarg relations / ranges / sets, tensor allocation sizes, free symbols), as expression trees over the kernarg
scalars. ``pack`` fills the segment by argument name; ``validate`` evaluates every contract item for one concrete launch and raises
``ContractError`` naming the violated item - a launch that passes is inside what the kernel was verified for.
"""
import struct

SCHEMA = 1


class ContractError(ValueError):
    pass


def eval_ext(e, ka, grid, syms):
    """Evaluates an expression tree: {"c"} | {"ka": offset} | {"grid": axis} | {"sym": name} | {"add"|"sub"|"mul": [E, E]} |
    {"ceil_div"|"floor_div": [E, k]}."""
    if "c" in e:
        return int(e["c"])
    if "ka" in e:
        off = int(e["ka"])
        if off not in ka:
            raise ContractError(f"contract reads kernarg offset 0x{off:x}, which is not a scalar argument")
        return ka[off]
    if "grid" in e:
        return int(grid[int(e["grid"])])
    if "sym" in e:
        n = e["sym"]
        if n not in syms:
            raise ContractError(f"contract symbol {n} not supplied")
        return int(syms[n])
    for op in ("add", "sub", "mul", "ceil_div", "floor_div"):
        if op in e:
            a, b = e[op]
            x = eval_ext(a, ka, grid, syms)
            y = eval_ext(b, ka, grid, syms) if isinstance(b, dict) else int(b)
            if op == "add":
                return x + y
            if op == "sub":
                return x - y
            if op == "mul":
                return x * y
            if y <= 0:
                raise ContractError(f"{op} by non-positive {y}")
            return -((-x) // y) if op == "ceil_div" else x // y
    raise ContractError(f"unknown expression node {e}")


def fmt_ext(e):
    """Infix rendering for messages."""
    if "c" in e:
        return str(e["c"])
    if "ka" in e:
        return f"ka(0x{int(e['ka']):x})"
    if "grid" in e:
        return f"grid({e['grid']})"
    if "sym" in e:
        return e["sym"]
    for op, s in (("add", "+"), ("sub", "-"), ("mul", "*")):
        if op in e:
            return f"({fmt_ext(e[op][0])}{s}{fmt_ext(e[op][1])})"
    for op, s in (("ceil_div", "ceil"), ("floor_div", "floor")):
        if op in e:
            a, b = e[op]
            return f"{s}({fmt_ext(a)}/{b if not isinstance(b, dict) else fmt_ext(b)})"
    return str(e)


class KernelInfo:
    """Parsed ``amdc jit-info`` object."""

    def __init__(self, d):
        if d.get("schema") != SCHEMA:
            raise ValueError(f"jit-info schema {d.get('schema')} unsupported (expected {SCHEMA})")
        self.raw = d
        self.kernel = d["kernel"]
        self.symbol = d["symbol"]
        self.block = tuple(d["block"])
        self.cluster_dims = int(d.get("cluster_dims") or 0)
        self.dynamic_cluster = bool(d.get("dynamic_cluster"))
        self.kernarg_size = int(d["kernarg_size"])
        self.args = sorted(d["args"], key=lambda a: a["offset"])
        self.by_name = {a["name"]: a for a in self.args}
        self.contract = d.get("contract", {})
        self.specialize = d.get("specialize", {}) or {}
        end = 0
        for a in self.args:
            if a["offset"] < end:
                raise ValueError(f"{self.kernel}: argument {a['name']} overlaps the previous one")
            end = a["offset"] + a["size"]
        if end > self.kernarg_size:
            raise ValueError(f"{self.kernel}: arguments end at {end} > kernarg_size {self.kernarg_size}")
        # one struct for the whole segment (fast path of `pack`): fields in offset order, padding as pad bytes
        fmt, pos, names, kinds = "<", 0, [], []
        for a in self.args:
            if a["offset"] > pos:
                fmt += f"{a['offset'] - pos}x"
            if a["kind"] == "pad":
                fmt += f"{a['size']}x"
            else:
                code = {"ptr": "Q", "i32": "i", "u32": "I", "f32": "f"}.get(a["kind"])
                if code is None:
                    raise ValueError(f"{self.kernel}: argument {a['name']} of unsupported kind {a['kind']}")
                nat = 8 if code == "Q" else 4
                fmt += code + (f"{a['size'] - nat}x" if a["size"] > nat else "")
                names.append(a["name"])
                kinds.append(a["kind"])
            pos = a["offset"] + a["size"]
        if self.kernarg_size > pos:
            fmt += f"{self.kernarg_size - pos}x"
        self._struct = struct.Struct(fmt)
        self._names = names
        self._scalar_idx = [(i, a["offset"], a["kind"]) for i, a in enumerate(a2 for a2 in self.args if a2["kind"] != "pad") if a["kind"] != "ptr"]
        self._spec = [(n, a["specialized"]) for n, a in ((a["name"], a) for a in self.args) if a.get("specialized") is not None]
        self._validated = set()

    def tensor_args(self):
        return [a["name"] for a in self.args if a["kind"] == "ptr"]


def pack_fast(info: KernelInfo, values: dict):
    """`pack` through the precompiled segment struct: returns (bytes, scalars) where scalars = the tuple of non-pointer argument values (the
    key of the validation memo). Raises ContractError on a missing / unknown / out-of-range / mismatching-specialization argument."""
    try:
        vals = [values[n] for n in info._names]
    except KeyError as e:
        raise ContractError(f"{info.kernel}: missing argument {e.args[0]}") from None
    if len(values) != len(vals):
        raise ContractError(f"{info.kernel}: unknown argument(s) {sorted(set(values) - set(info._names))}")
    for n, sv in info._spec:
        if values[n] != sv:
            raise ContractError(f"{info.kernel}: argument {n} = {values[n]}, but the kernel is specialized for {sv}")
    try:
        buf = info._struct.pack(*vals)
    except struct.error as e:
        pack(info, values)  # names the offending argument
        raise ContractError(f"{info.kernel}: {e}") from None
    return buf, tuple(vals[i] for i, _, _ in info._scalar_idx)


def scalars_to_ka(info: KernelInfo, scalars):
    ka = {}
    for (i, off, kind), v in zip(info._scalar_idx, scalars):
        ka[off] = struct.unpack("<I", struct.pack("<f", v))[0] if kind == "f32" else int(v) & 0xFFFFFFFF
    return ka


def validate_memo(info: KernelInfo, scalars, grid, syms: dict, sizes: dict):
    """`validate` with a per-kernel memo of the launches already proven inside the contract (pointers do not enter the contract; sizes do)."""
    key = (scalars, tuple(grid), tuple(sorted(syms.items())), tuple(sorted(sizes.items())))
    if key in info._validated:
        return
    validate(info, scalars_to_ka(info, scalars), grid, syms, sizes)
    if len(info._validated) > 4096:
        info._validated.clear()
    info._validated.add(key)


def pack(info: KernelInfo, values: dict):
    """Packs the kernarg segment. ``values``: name -> int (pointers / integers) or float (f32). Every non-padding argument must be given;
    a specialized argument must equal its specialized value (the kernel uses the constant). Returns (bytes, {offset: u32 value})."""
    buf = bytearray(info.kernarg_size)
    ka = {}
    unknown = set(values) - set(info.by_name)
    if unknown:
        raise ContractError(f"{info.kernel}: unknown argument(s) {sorted(unknown)}")
    for a in info.args:
        kind, name, off = a["kind"], a["name"], a["offset"]
        if kind == "pad":
            continue
        if name not in values:
            raise ContractError(f"{info.kernel}: missing argument {name}")
        v = values[name]
        spec = a.get("specialized")
        if spec is not None and v != spec:
            raise ContractError(f"{info.kernel}: argument {name} = {v}, but the kernel is specialized for {spec}")
        if kind == "ptr":
            struct.pack_into("<Q", buf, off, int(v))
        elif kind == "i32":
            if not -(1 << 31) <= int(v) < (1 << 31):
                raise ContractError(f"{name} = {v} does not fit i32")
            struct.pack_into("<i", buf, off, int(v))
            ka[off] = int(v) & 0xFFFFFFFF
        elif kind == "u32":
            if not 0 <= int(v) < (1 << 32):
                raise ContractError(f"{name} = {v} does not fit u32")
            struct.pack_into("<I", buf, off, int(v))
            ka[off] = int(v)
        elif kind == "f32":
            struct.pack_into("<f", buf, off, float(v))
            ka[off] = struct.unpack_from("<I", buf, off)[0]
        else:
            raise ContractError(f"{info.kernel}: argument {name} of unsupported kind {kind}")
    # specialized args keep their value in the contract as constants already; also expose them as ka for expressions that still read them
    return bytes(buf), ka


def validate(info: KernelInfo, ka: dict, grid, syms: dict, sizes: dict):
    """Checks one launch against the contract. ``sizes``: pointer argument name -> addressable bytes."""
    c = info.contract
    grid = (tuple(grid) + (1, 1, 1))[:3]
    for s in c.get("syms", []):
        if s["name"] not in syms:
            # kernel-internal names (e.g. KL, the first key of a KV split) are not host inputs; a contract expression that needs an
            # unsupplied symbol fails in eval_ext
            continue
        v = syms[s["name"]]
        if v < s["lo"] or (s.get("hi") is not None and v > s["hi"]):
            raise ContractError(f"{info.kernel}: symbol {s['name']} = {v} outside [{s['lo']}, {s.get('hi')}]")
    for g in c.get("grid", []):
        want = eval_ext(g["ext"], ka, grid, syms)
        if grid[g["axis"]] != want:
            raise ContractError(f"{info.kernel}: grid[{g['axis']}] = {grid[g['axis']]}, the contract requires {fmt_ext(g['ext'])} = {want}")
    for r in c.get("ka_is", []):
        want = eval_ext(r["ext"], ka, grid, syms)
        have = ka.get(r["offset"])
        if have != want:
            raise ContractError(f"{info.kernel}: kernarg 0x{r['offset']:x} = {have}, the contract requires {fmt_ext(r['ext'])} = {want}")
    for r in c.get("ka_range", []):
        have = ka.get(r["offset"])
        if have is None or have < r["lo"] or (r.get("hi") is not None and have > r["hi"]):
            raise ContractError(f"{info.kernel}: kernarg 0x{r['offset']:x} = {have} outside [{r['lo']}, {r.get('hi')}]")
    for r in c.get("ka_set", []):
        have = ka.get(r["offset"])
        if have not in r["values"]:
            raise ContractError(f"{info.kernel}: kernarg 0x{r['offset']:x} = {have} not in {r['values']}")
    for r in c.get("ka_pow2", []):
        # 1 << kernarg == expr (e.g. lg_s and S of a kv split)
        have = ka.get(r["offset"])
        want = eval_ext(r["ext"], ka, grid, syms)
        if have is None or not 0 <= have < 31 or (1 << have) != want:
            raise ContractError(f"{info.kernel}: 1 << kernarg 0x{r['offset']:x} = 1 << {have}, the contract requires {fmt_ext(r['ext'])} = {want}")
    for t in c.get("tensors", []):
        need = eval_ext(t["alloc_bytes"], ka, grid, syms)
        have = sizes.get(t["arg"])
        if have is None:
            raise ContractError(f"{info.kernel}: no buffer size for {t['arg']}")
        if have < need:
            raise ContractError(f"{info.kernel}: {t['arg']} has {have} bytes, the contract requires {fmt_ext(t['alloc_bytes'])} = {need}")
