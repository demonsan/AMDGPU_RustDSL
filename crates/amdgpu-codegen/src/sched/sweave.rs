//! Sync weave (docs/sync-weave-design.md): the order of a WMMA window block. The WMMAs are the skeleton (program order); the LDS fragment
//! loads are issued in groups of `gl` between groups of `gw` WMMAs; every other instruction (address arithmetic, waits, barriers, the tensor
//! issue) keeps its place relative to the WMMA stream: it is emitted as soon as it is ready AND at least as many WMMAs as preceded it in the
//! original order have been emitted (its anchor). The order is accepted only if it keeps every edge of the dependence graph; the waits are
//! recomputed afterwards by the scheduler's wait pass and the result goes through the usual verification.

use super::depgraph::Graph;
use crate::mir::*;

/// Opt-in parameters: `sweave=GL/GW[/LEAD[/HOIST]]` (scheduler token).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// loads per group
    pub gl: usize,
    /// WMMAs per group
    pub gw: usize,
    /// WMMAs emitted before the first load group
    pub lead: usize,
    /// > 0: the end-of-window synchronisation (every non-WMMA instruction after the last WMMA: waits, barrier signal / wait, the leader's
    /// cluster signal) is anchored `hoist` WMMAs earlier, so the tail WMMAs (registers only) overlap the barrier round trip; the loads keep
    /// their authored anchors in this mode (no regrouping)
    pub hoist: usize,
}

impl Params {
    pub fn parse(v: &str) -> Option<Params> {
        let p: Vec<usize> = v.split('/').map(|x| x.parse().ok()).collect::<Option<Vec<_>>>()?;
        match p.as_slice() {
            [gl, gw] if *gl > 0 && *gw > 0 => Some(Params { gl: *gl, gw: *gw, lead: 0, hoist: 0 }),
            [gl, gw, lead] if *gl > 0 && *gw > 0 => Some(Params { gl: *gl, gw: *gw, lead: *lead, hoist: 0 }),
            [gl, gw, lead, hoist] if *gl > 0 && *gw > 0 => Some(Params { gl: *gl, gw: *gw, lead: *lead, hoist: *hoist }),
            _ => None,
        }
    }
}

fn is_wmma(i: &MInst) -> bool {
    crate::op_attrs::attrs(i.op).cost.pipe == super::model::Pipe::Mfma
}

fn is_lds_load(i: &MInst) -> bool {
    let mn = crate::op_attrs::attrs(i.op).mnemonic;
    mn.starts_with("ds_read") || mn.starts_with("ds_load")
}

/// Does the block qualify (a window: at least 16 WMMAs and 16 LDS loads)?
pub fn qualifies(insts: &[MInst]) -> bool {
    insts.iter().filter(|i| is_wmma(i)).count() >= 16 && insts.iter().filter(|i| is_lds_load(i)).count() >= 16
}

/// The woven order (a permutation of the block's indices), or None when the policy would break a dependence.
pub fn order(insts: &[MInst], g: &Graph, p: Params) -> Option<Vec<usize>> {
    let n = insts.len();
    let w: Vec<bool> = insts.iter().map(is_wmma).collect();
    // (hoist mode: the loads are anchored like the rest)
    let l: Vec<bool> = insts.iter().map(|i| p.hoist == 0 && is_lds_load(i)).collect();
    // anchor of a non-WMMA instruction: the WMMAs before it in the original order
    let mut anchor = vec![0usize; n];
    let mut seen = 0usize;
    for i in 0..n {
        anchor[i] = seen;
        if w[i] {
            seen += 1;
        }
    }
    // the tail synchronisation `hoist` WMMAs earlier
    if p.hoist > 0 {
        for i in 0..n {
            // only the synchronisation itself (waits, barriers: fences); address / descriptor arithmetic of the tail stays where it is
            // (hoisting it would lengthen its scalar live ranges across the tail WMMAs)
            if !w[i] && anchor[i] == seen && g.eff[i].fence != super::effects::Fence::None {
                anchor[i] = seen.saturating_sub(p.hoist);
            }
        }
    }
    let mut placed = vec![false; n];
    let mut out: Vec<usize> = Vec::with_capacity(n);
    let mut nw = 0usize;
    let ready = |i: usize, placed: &[bool]| !placed[i] && g.preds[i].iter().all(|&(q, _)| placed[q]);
    let mut first_group = true;
    while out.len() < n {
        let before = out.len();
        // 1. the anchored rest, as soon as ready (repeat: one may enable the next)
        loop {
            let mut any = false;
            for i in 0..n {
                if !w[i] && !l[i] && anchor[i] <= nw && ready(i, &placed) {
                    placed[i] = true;
                    out.push(i);
                    any = true;
                }
            }
            if !any {
                break;
            }
        }
        // 2. a load group (after the lead WMMAs)
        if !first_group || nw >= p.lead {
            let mut k = 0;
            for i in 0..n {
                if k == p.gl {
                    break;
                }
                if l[i] && ready(i, &placed) {
                    placed[i] = true;
                    out.push(i);
                    k += 1;
                }
            }
            first_group = false;
        }
        // 3. a WMMA group (program order)
        let mut k = 0;
        for i in 0..n {
            if k == (if first_group { p.lead.max(1) } else { p.gw }) {
                break;
            }
            if w[i] {
                if placed[i] {
                    continue;
                }
                if !ready(i, &placed) {
                    break;
                }
                placed[i] = true;
                out.push(i);
                nw += 1;
                k += 1;
            }
        }
        // no progress: the oldest ready instruction (keeps the policy total)
        if out.len() == before {
            let i = (0..n).find(|&i| ready(i, &placed))?;
            placed[i] = true;
            out.push(i);
            if w[i] {
                nw += 1;
            }
        }
    }
    let mut pos = vec![0usize; n];
    for (k, &i) in out.iter().enumerate() {
        pos[i] = k;
    }
    if (0..n).all(|i| g.succs[i].iter().all(|&(j, _)| pos[i] < pos[j])) {
        Some(out)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::Params;

    #[test]
    fn params_parse() {
        assert_eq!(Params::parse("44/32"), Some(Params { gl: 44, gw: 32, lead: 0, hoist: 0 }));
        assert_eq!(Params::parse("20/8/8"), Some(Params { gl: 20, gw: 8, lead: 8, hoist: 0 }));
        assert_eq!(Params::parse("1/1/0/32"), Some(Params { gl: 1, gw: 1, lead: 0, hoist: 32 }));
        assert_eq!(Params::parse("0/8"), None);
        assert_eq!(Params::parse("x"), None);
    }
}
