//! Set membership, set algebra, big-union, disjointness, and single-element
//! set mutation instruction handlers for the Tier 2 register VM executor.

use diodor_values::{Enumeration, Value};

use super::super::super::ir::Instr;
use super::super::super::value::ScalarReg;
use super::super::{ExecCtx, borrow_or_mat, fast_set_card};
use super::OP_SET_TO_REV_SEQ;
use super::cache_builders::{cached_remove_singleton, cached_union_singleton, eval_set_subset};
use super::family_disjoint::{
    eval_big_union, eval_big_union_to_bitset, eval_choose_unique_owner_fast, eval_set_disjoint,
    eval_set_disjoint_big_union, eval_set_disjoint_big_union_except,
    try_disjoint_big_union_except_bitset,
};
use super::set_eval::{eval_set_bin, fast_replace_elem};

impl ExecCtx<'_, '_, '_, '_> {
    pub(super) fn step_choose_unique_owner(&mut self, dst: u8, family: u8, elem: u8, miss: u16) {
        let mut f_tmp = None;
        let mut e_tmp = None;
        let found = {
            let Some(fam) = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                family,
                &mut f_tmp,
            ) else {
                self.pc = usize::from(miss);
                return;
            };
            let Some(el) = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                elem,
                &mut e_tmp,
            ) else {
                self.pc = usize::from(miss);
                return;
            };
            eval_choose_unique_owner_fast(
                &mut self.scratch.update_cache,
                &self.prog.shared,
                fam,
                el,
                self.native,
            )
        };
        if let Some(val) = found {
            self.scratch.regs.set_boxed(dst, val);
        } else {
            self.pc = usize::from(miss);
        }
    }

    pub(super) fn step_ref_choose_unique_owner(
        &mut self,
        dst: u8,
        family: u8,
        elem: u8,
        miss: u16,
    ) {
        let Some(fam) = self.refs[usize::from(family)] else {
            self.pc = usize::from(miss);
            return;
        };
        let mut e_tmp = None;
        let found = {
            let Some(el) = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                elem,
                &mut e_tmp,
            ) else {
                self.pc = usize::from(miss);
                return;
            };
            eval_choose_unique_owner_fast(
                &mut self.scratch.update_cache,
                &self.prog.shared,
                fam,
                el,
                self.native,
            )
        };
        if let Some(val) = found {
            self.scratch.regs.set_boxed(dst, val);
        } else {
            self.pc = usize::from(miss);
        }
    }

    pub(super) fn step_set_ops(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::SetCard { dst, src } => {
                let n = if let ScalarReg::Bitset64 { bits, .. } = self.scratch.regs.get(src) {
                    i32::try_from(bits.count_ones()).ok()?
                } else {
                    let mut s_tmp = None;
                    let s = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        src,
                        &mut s_tmp,
                    )?;
                    fast_set_card(s, self.native)?
                };
                self.scratch.regs.set_int(dst, n);
            }
            Instr::IntRange { dst, lo, hi } => {
                let (ScalarReg::Int(l), ScalarReg::Int(h)) =
                    (self.scratch.regs.get(lo), self.scratch.regs.get(hi))
                else {
                    return None;
                };
                self.scratch.regs.set_boxed(dst, Value::interval(l, h));
            }
            Instr::RefSetCard { dst, src } => {
                let s = self.refs[usize::from(src)]?;
                self.scratch
                    .regs
                    .set_int(dst, fast_set_card(s, self.native)?);
            }
            Instr::SetContains {
                dst,
                set,
                elem,
                negate,
            } => return self.step_set_contains(dst, set, elem, negate),
            _ => return self.step_set_algebra(instr),
        }
        Some(())
    }

    fn step_set_contains(&mut self, dst: u8, set: u8, elem: u8, negate: bool) -> Option<()> {
        let (mut s_tmp, mut e_tmp) = (None, None);
        let has = {
            let s = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                set,
                &mut s_tmp,
            )?;
            let e = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                elem,
                &mut e_tmp,
            )?;
            super::super::scalar::fast_explicit_set_contains_cached(
                &mut self.scratch.update_cache,
                s,
                e,
                self.native,
            )?
        };
        self.scratch.regs.set_bool(dst, has ^ negate);
        Some(())
    }

    fn step_set_algebra(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::SetSubset {
                dst,
                lhs,
                rhs,
                strict,
            } => {
                let (mut a_tmp, mut b_tmp) = (None, None);
                let ok = {
                    let a = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        lhs,
                        &mut a_tmp,
                    )?;
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        rhs,
                        &mut b_tmp,
                    )?;
                    eval_set_subset(&mut self.scratch.update_cache, a, b, strict, self.native)?
                };
                self.scratch.regs.set_bool(dst, ok);
            }
            Instr::SetBin { dst, op, lhs, rhs } => {
                let (mut a_tmp, mut b_tmp) = (None, None);
                let out = {
                    let a = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        lhs,
                        &mut a_tmp,
                    )?;
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        rhs,
                        &mut b_tmp,
                    )?;
                    eval_set_bin(&mut self.scratch.update_cache, op, a, b, self.native)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::SetUnionSingleton { .. }
            | Instr::RefSetUnionSingleton { .. }
            | Instr::SetRemoveElem { .. }
            | Instr::RefSetRemoveElem { .. }
            | Instr::SetReplaceElem { .. }
            | Instr::RefSetReplaceElem { .. } => return self.step_set_singleton(instr),
            _ => return self.step_set_union_disjoint(instr),
        }
        Some(())
    }

    pub(super) fn step_big_union_or_choose(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::BigUnion { dst, src } => {
                let mut s_tmp = None;
                let out = {
                    let s = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        src,
                        &mut s_tmp,
                    )?;
                    eval_big_union(&mut self.scratch.update_cache, s, self.native)?
                };
                self.scratch.regs.set_boxed(dst, out);
                Some(())
            }
            Instr::RefBigUnion { dst, src } => {
                let s = self.refs[usize::from(src)]?;
                let out = eval_big_union(&mut self.scratch.update_cache, s, self.native)?;
                self.scratch.regs.set_boxed(dst, out);
                Some(())
            }
            Instr::BigUnionToBitset { dst, src, univ }
            | Instr::RefBigUnionToBitset { dst, src, univ } => self.step_big_union_to_bitset(
                dst,
                src,
                univ,
                matches!(instr, Instr::RefBigUnionToBitset { .. }),
            ),
            Instr::ChooseUniqueOwner {
                dst,
                family,
                elem,
                miss,
            } => {
                self.step_choose_unique_owner(dst, family, elem, miss);
                Some(())
            }
            Instr::RefChooseUniqueOwner {
                dst,
                family,
                elem,
                miss,
            } => {
                self.step_ref_choose_unique_owner(dst, family, elem, miss);
                Some(())
            }
            _ => None,
        }
    }

    fn step_big_union_to_bitset(
        &mut self,
        dst: u8,
        src: u8,
        univ: u16,
        is_ref: bool,
    ) -> Option<()> {
        let u = self.prog.shared.universes.get(usize::from(univ))?;
        let mut s_tmp = None;
        let bits = {
            let s = if is_ref {
                self.refs[usize::from(src)]?
            } else {
                borrow_or_mat(
                    &self.scratch.regs,
                    &self.prog.shared,
                    &mut self.scratch.bitset_cache,
                    src,
                    &mut s_tmp,
                )?
            };
            eval_big_union_to_bitset(
                &mut self.scratch.update_cache,
                s,
                self.prog.shared.id,
                univ,
                u,
                &self.prog.shared.atoms,
                self.native,
            )?
        };
        self.scratch.regs.set_bitset(dst, univ, bits);
        Some(())
    }

    fn step_set_union_disjoint(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::BigUnion { .. }
            | Instr::RefBigUnion { .. }
            | Instr::BigUnionToBitset { .. }
            | Instr::RefBigUnionToBitset { .. }
            | Instr::ChooseUniqueOwner { .. }
            | Instr::RefChooseUniqueOwner { .. } => self.step_big_union_or_choose(instr),
            Instr::SetToRevSeq { dst, src } => self.step_set_to_rev_seq(dst, src),
            Instr::FilterEdgesMulti {
                dst,
                verts,
                edges,
                sources,
            } => self.step_filter_edges_multi(dst, verts, edges, sources),
            Instr::DagDescendants {
                dst,
                verts,
                edges,
                sources,
                include_sources,
            } => self.step_dag_descendants(dst, verts, edges, sources, include_sources),
            Instr::DagLinInit {
                dag,
                leader,
                base_v,
                base_hit,
            } => self.step_dag_lin_init(dag, leader, base_v, base_hit),
            Instr::DagLinIterNext { dst, done } => self.step_dag_lin_iter_next(dst, done),
            Instr::DagLinMarkLeader { key } => self.step_dag_lin_mark_leader(key),
            Instr::DagLinRun {
                dst,
                init_key,
                exact_max,
            } => self.step_dag_lin_run(dst, init_key, exact_max),
            Instr::RefFilterTupleFieldEq {
                dst,
                set,
                target,
                idx,
                empty_zero,
            } => self.step_ref_filter_tuple_field_eq(dst, set, target, idx, empty_zero),
            _ => self.step_set_disjoint(instr),
        }
    }

    fn step_set_to_rev_seq(&mut self, dst: u8, src: u8) -> Option<()> {
        let mut s_tmp = None;
        let out = {
            let s = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                src,
                &mut s_tmp,
            )?;
            let dummy = Value::int(0);
            let slot = self
                .scratch
                .update_cache
                .lookup_op(OP_SET_TO_REV_SEQ, s, &dummy);
            if let Some((_, _, Some(hit))) = slot {
                hit
            } else {
                let mut vals: Vec<Value> = self
                    .native
                    .enumerate(s, Enumeration::Normalized)
                    .ok()?
                    .collect();
                vals.reverse();
                let res = Value::tuple(vals).ok()?;
                if let Some((idx, tag, _)) = slot {
                    self.scratch.update_cache.store_op(
                        idx,
                        OP_SET_TO_REV_SEQ,
                        tag,
                        s,
                        &dummy,
                        &res,
                    );
                }
                res
            }
        };
        self.scratch.regs.set_boxed(dst, out);
        Some(())
    }

    pub(super) fn step_set_disjoint(&mut self, instr: Instr) -> Option<()> {
        let (dst, a_reg, b_reg, negate, is_big_union) = match instr {
            Instr::SetDisjoint {
                dst,
                lhs,
                rhs,
                negate,
            } => (dst, lhs, rhs, negate, false),
            Instr::SetDisjointBigUnion {
                dst,
                set,
                family,
                negate,
            } => (dst, set, family, negate, true),
            Instr::SetDisjointBigUnionExcept { .. }
            | Instr::RefSetDisjointBigUnionExcept { .. } => {
                return self.step_set_disjoint_except(instr);
            }
            _ => return None,
        };
        let (mut a_tmp, mut b_tmp) = (None, None);
        let disjoint = {
            let a = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                a_reg,
                &mut a_tmp,
            )?;
            let b = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                b_reg,
                &mut b_tmp,
            )?;
            if is_big_union {
                eval_set_disjoint_big_union(&mut self.scratch.update_cache, a, b, self.native)?
            } else {
                eval_set_disjoint(&mut self.scratch.update_cache, a, b, self.native)?
            }
        };
        self.scratch.regs.set_bool(dst, disjoint ^ negate);
        Some(())
    }

    pub(super) fn step_set_disjoint_except(&mut self, instr: Instr) -> Option<()> {
        let (dst, set_reg, skip_reg, negate, fam_slot, fam_reg) = match instr {
            Instr::SetDisjointBigUnionExcept {
                dst,
                set,
                family,
                skip,
                negate,
            } => (dst, set, skip, negate, None, family),
            Instr::RefSetDisjointBigUnionExcept {
                dst,
                set,
                family,
                skip,
                negate,
            } => (dst, set, skip, negate, Some(family), 0),
            _ => return None,
        };
        let (mut s_tmp, mut k_tmp, mut f_tmp) = (None, None, None);
        let disjoint = {
            let fam = match fam_slot {
                Some(r) => self.refs[usize::from(r)]?,
                None => borrow_or_mat(
                    &self.scratch.regs,
                    &self.prog.shared,
                    &mut self.scratch.bitset_cache,
                    fam_reg,
                    &mut f_tmp,
                )?,
            };
            if let Some(res) = try_disjoint_big_union_except_bitset(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                &self.scratch.update_cache,
                (set_reg, skip_reg, fam),
                self.native,
            ) {
                res
            } else {
                let regs = &self.scratch.regs;
                let shared = &self.prog.shared;
                let bcache = &mut self.scratch.bitset_cache;
                let s = borrow_or_mat(regs, shared, bcache, set_reg, &mut s_tmp)?;
                let skip = borrow_or_mat(regs, shared, bcache, skip_reg, &mut k_tmp)?;
                eval_set_disjoint_big_union_except(
                    &mut self.scratch.update_cache,
                    s,
                    fam,
                    skip,
                    self.native,
                )?
            }
        };
        self.scratch.regs.set_bool(dst, disjoint ^ negate);
        Some(())
    }

    #[inline]
    pub(super) fn step_set_singleton(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::SetUnionSingleton { dst, set, elem } => {
                let (mut s_tmp, mut e_tmp) = (None, None);
                let out = {
                    let s = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        set,
                        &mut s_tmp,
                    )?;
                    let e = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        elem,
                        &mut e_tmp,
                    )?;
                    cached_union_singleton(&mut self.scratch.update_cache, s, e, self.native)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::RefSetUnionSingleton { dst, set, elem } => {
                let s = self.refs[usize::from(set)]?;
                let mut e_tmp = None;
                let out = {
                    let e = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        elem,
                        &mut e_tmp,
                    )?;
                    cached_union_singleton(&mut self.scratch.update_cache, s, e, self.native)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::SetRemoveElem { .. } | Instr::RefSetRemoveElem { .. } => {
                return self.step_set_remove(instr);
            }
            Instr::SetReplaceElem { .. } | Instr::RefSetReplaceElem { .. } => {
                return self.step_set_replace(instr);
            }
            _ => return None,
        }
        Some(())
    }

    #[inline]
    pub(super) fn step_set_remove(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::SetRemoveElem { dst, set, elem } => {
                let (mut s_tmp, mut e_tmp) = (None, None);
                let out = {
                    let s = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        set,
                        &mut s_tmp,
                    )?;
                    let e = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        elem,
                        &mut e_tmp,
                    )?;
                    cached_remove_singleton(&mut self.scratch.update_cache, s, e, self.native)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::RefSetRemoveElem { dst, set, elem } => {
                let s = self.refs[usize::from(set)]?;
                let mut e_tmp = None;
                let out = {
                    let e = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        elem,
                        &mut e_tmp,
                    )?;
                    cached_remove_singleton(&mut self.scratch.update_cache, s, e, self.native)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            _ => return None,
        }
        Some(())
    }

    #[inline]
    pub(super) fn step_set_replace(&mut self, instr: Instr) -> Option<()> {
        let (dst, set_ref, set_reg, rem_reg, add_reg) = match instr {
            Instr::SetReplaceElem {
                dst,
                set,
                remove,
                add,
            } => (dst, None, set, remove, add),
            Instr::RefSetReplaceElem {
                dst,
                set,
                remove,
                add,
            } => (dst, Some(set), 0, remove, add),
            _ => return None,
        };
        let (mut s_tmp, mut r_tmp, mut a_tmp) = (None, None, None);
        let out = {
            let s = match set_ref {
                Some(r) => self.refs[usize::from(r)]?,
                None => borrow_or_mat(
                    &self.scratch.regs,
                    &self.prog.shared,
                    &mut self.scratch.bitset_cache,
                    set_reg,
                    &mut s_tmp,
                )?,
            };
            let rem = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                rem_reg,
                &mut r_tmp,
            )?;
            let add = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                add_reg,
                &mut a_tmp,
            )?;
            fast_replace_elem(s, rem, add.clone(), self.native)?
        };
        self.scratch.regs.set_boxed(dst, out);
        Some(())
    }
}
