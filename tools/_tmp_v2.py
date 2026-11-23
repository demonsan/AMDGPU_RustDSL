def edit(path, fn):
    raw = open(path, encoding='utf-8', newline='').read(); crlf = '\r\n' in raw
    t = fn(raw.replace('\r\n', '\n'))
    open(path, 'w', encoding='utf-8', newline='').write(t.replace('\n', '\r\n') if crlf else t)


def rep(t, a, b, count=1):
    assert a in t, a[:120]
    return t.replace(a, b, count)


def body(t):
    t = rep(t, '    pub vipf: bool,\n', '    pub vipf: bool,\n    /// `vnocarry2`: the vendor-style tile boundary of the carry-less persistent vloop: the last edge issues no dummy stage, the epilogue\'s stores are not waited for, the next tile refills stages 0 / 1 at once, stage 2 after the half-0 store retired, stage 3 after the half-1 store retired (counted waits)\n    pub vnocarry2: bool,\n')
    # prologue
    t = rep(t, '''        if persist {
            let first = self.first_tile.expect("first tile");
            for s_a in 0..2i32 {''', '''        let v2 = self.vnocarry2;
        if v2 {
            // the queue of the wave at a tile start: [half-0 store, half-1 store] of the previous tile (none in the first tile: the waits are then no-ops); stage 0 / 1 go into the free slots 0 / 1,
            // stage 2 into the slot half 0 was staged in once `wait_tensor(5)` has retired that store (the oldest of 5 operations: [h0, h1, s0, s0, s1, s1] minus itself), stage 3 into half 1's slot once
            // `wait_tensor(6)` has retired the half-1 store; every wave refills the bytes its own store read (the staging slice of wave w is the half of the slot this wave loads)
            for st in 0..2i32 {
                self.stage_impl(b, role, &amdgpu_dsl::I32::c(st * ks_stage), &SlotIdx::new(Opnd::I32(st), Opnd::I32(0)));
            }
            b.wait_tensor(5);
            self.stage_impl(b, role, &amdgpu_dsl::I32::c(2 * ks_stage), &SlotIdx::new(Opnd::I32(2), Opnd::I32(0)));
            b.wait_tensor(6);
            self.stage_impl(b, role, &amdgpu_dsl::I32::c(3 * ks_stage), &SlotIdx::new(Opnd::I32(3), Opnd::I32(0)));
            b.wait_tensor(6);
        } else if persist {
            let first = self.first_tile.expect("first tile");
            for s_a in 0..2i32 {''')
    t = rep(t, 'amdgpu_dsl::Ext::c(if persist { 12 } else { 4 })', 'amdgpu_dsl::Ext::c(if persist { 12 } else if self.vnocarry2 { 8 } else { 4 })')
    # edge kinds: waits
    t = rep(t, '''                    (2, 3) => 2,
                    _ => 4,
                };''', '''                    (2, 3) => 2,
                    (4, 1) => 2,
                    (4, 2) | (4, 3) => 0,
                    _ => 4,
                };''')
    t = rep(t, 'let skip_next = kind == 2 && j == 3;', 'let skip_next = (kind == 2 || kind == 4) && j == 3;')
    # stage issue: none for kind 4
    t = rep(t, '''                        match kind {
                            0 => match j {''', '''                        match kind {
                            4 => {}   // the last edge of a vnocarry2 tile issues nothing (the next tile refills its own ring)
                            0 => match j {''')
    # control structure
    t = rep(t, '        if !persist {\n            // ---- the loop over back edges (a steady edge each; the dummy stages past the end are drained afterwards)', '''        if v2 {
            // ---- carry-less persistent, vendor-style boundary: the steady edges 0 .. nb - 2 (a loop of kind 1), then the last edge (straight-line, kind 4: no stage issue, no drain)
            let z = b.c_i32(0);
            let mut inits: Vec<(DType, Opnd)> = vec![(DType::I32, Opnd::Val(z))];
            inits.extend(state.iter().cloned());
            let vars = b.begin_loop(&inits);
            let ev_ = vars[0];
            self.bind_state(&vars[1..1 + ns]);
            b.assume_trusted(ev_, amdgpu_dsl::Ext::c(0), nkv_bound.clone(), "back-edge counter (vloop, vnocarry2): the steady edges 0 .. nkv / 4 - 2");
            edge(self, b, 1, Opnd::Var(ev_), varx(ev_));
            let e1 = b.bind_i32(varx(ev_) + 1);
            b.set_var(ev_, Opnd::Val(e1));
            let nbm1 = b.bind_i32(ev(nb) - 1);
            let stop = b.bind_cond(!ev(e1).lt(ev(nbm1)));
            b.break_if(stop);
            b.end_loop();
            let mut inits2: Vec<(DType, Opnd)> = Vec::new();
            for k in 0..ns {
                inits2.push((state[k].0, Opnd::Var(vars[1 + k])));
            }
            let vs2 = b.declare_vars(&inits2);
            self.bind_state(&vs2);
            edge(self, b, 4, Opnd::Var(ev_), varx(ev_));
        } else if !persist {
            // ---- the loop over back edges (a steady edge each; the dummy stages past the end are drained afterwards)''')
    return t


edit('crates/amdgpu-stage/src/gemm/tdm_f4.rs', body)


def kern(t):
    t = rep(t, 'vipf: name.contains("_vipf"),', 'vipf: name.contains("_vipf"), vnocarry2: name.contains("_vnocarry2"),')
    # epilogue end: no wait for the stores in vnocarry2 (the barrier stays)
    t = rep(t, '''            if !ring.rcarry {
                b.wait_tensor(0);
                if persistent {
                    b.wait_lds(0);
                    b.barrier();
                }
            }
        } else if epi == 3 {''', '''            if !ring.rcarry {
                if !name.contains("_vnocarry2") {
                    b.wait_tensor(0);
                }
                if persistent {
                    b.wait_lds(0);
                    b.barrier();
                }
            }
        } else if epi == 3 {''')
    t = rep(t, 'if ring.epilogue_lds == 4 || ring.rcarry {\n            b.persistent_tile_overlap_stores();', 'if ring.epilogue_lds == 4 || ring.rcarry || name.contains("_vnocarry2") {\n            b.persistent_tile_overlap_stores();')
    t = rep(t, 'if ring.epilogue_lds == 4 || ring.carry {\n        b.wait_tensor(0);', 'if ring.epilogue_lds == 4 || ring.carry || name.contains("_vnocarry2") {\n        b.wait_tensor(0);')
    return t


edit('crates/amdgpu-kernels/src/probes/g1250_gemm.rs', kern)


def reg(t):
    return rep(t, '"vcarry", "vnocarry", "vipf",', '"vcarry", "vnocarry", "vnocarry2", "vipf",', 2)


edit('crates/amdgpu-kernels/src/registry.rs', reg)
print('ok')
