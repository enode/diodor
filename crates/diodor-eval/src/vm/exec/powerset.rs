//! Bitset and dynamic powerset iterator setup, guard attachment, and step
//! handlers for the Tier 2 register VM executor.

use diodor_values::{Enumeration, Value};

use super::super::ir::{DynPowersetGuard, Instr};
use super::super::value::{DynamicPowersetFilter, IterState, ProjectedPowersetFilter, ScalarReg};
use super::ExecCtx;
use super::powerset_mask::{
    advance_dynamic_powerset_mask, apply_dyn_powerset_elem_guard, apply_dyn_powerset_hamming1,
    apply_dyn_powerset_max_card, apply_dyn_powerset_min_card, bitset_from_elem_bits,
    dedup_projected_attrs, init_bitset_powerset_iter, materialize_powerset_subset,
    min_table_popcount, next_bitset_powerset_bits, powerset_full_mask,
};

impl ExecCtx<'_, '_, '_, '_> {
    pub(super) fn step_powerset_iter(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::IterPowerSetInit { iter, src } => {
                self.scratch.iters[usize::from(iter)] = self.init_powerset_iter(src)?;
            }
            Instr::IterPowerSetFilter {
                iter,
                buf,
                univ,
                table,
            } => {
                self.attach_powerset_filter(iter, buf, univ, table)?;
            }
            Instr::IterPowerSetDynGuard { iter, kind, src } => {
                self.attach_dyn_powerset_guard(iter, kind, src)?;
            }
            Instr::IterPowerSetProjGuard {
                iter,
                buf,
                kind,
                src,
            } => {
                self.attach_proj_powerset_guard(iter, buf, kind, src)?;
            }
            Instr::IterPowerSetBitsetFilter {
                iter,
                elem,
                has_req,
                exclude_full,
            } => {
                self.attach_bitset_powerset_filter(iter, elem, has_req, exclude_full)?;
            }
            Instr::IterPowerSetBitsetExcludeSet { iter, orig } => {
                self.attach_bitset_powerset_exclude_set(iter, orig)?;
            }
            Instr::IterPowerSetBitsetMinCard {
                iter,
                src,
                half_plus_one,
            } => {
                self.attach_bitset_powerset_min_card(iter, src, half_plus_one)?;
            }
            Instr::IterPowerSetBitsetHamming1 {
                iter,
                center,
                exclude_center,
            } => {
                self.attach_bitset_powerset_hamming1(iter, center, exclude_center)?;
            }
            Instr::IterPowerSetNext { iter, dst, done } => {
                let mut pc = self.pc;
                self.step_powerset_next(&mut pc, iter, dst, done)?;
                self.pc = pc;
            }
            _ => return None,
        }
        Some(())
    }

    fn attach_bitset_powerset_filter(
        &mut self,
        iter: u8,
        elem: u8,
        has_req: bool,
        exclude_full: bool,
    ) -> Option<()> {
        let IterState::BitsetPowerSet {
            univ,
            elem_bits,
            count,
            identity,
            req_mask,
            next_mask,
            limit,
            ..
        } = &mut self.scratch.iters[usize::from(iter)]
        else {
            return None;
        };
        let n = usize::from(*count);
        if exclude_full && *limit == (1_u32 << n) {
            *limit -= 1;
        }
        if has_req {
            let u = self.prog.shared.universes.get(usize::from(*univ))?;
            let bit = u.bit_of_reg_slot(&self.scratch.regs, elem, &self.prog.shared.atoms)?;
            let pos = if *identity {
                (usize::from(bit) < n).then_some(usize::from(bit))
            } else {
                elem_bits[..n].iter().position(|&b| b == bit)
            };
            if let Some(p) = pos {
                *req_mask |= 1_u32 << p;
                *next_mask |= *req_mask;
            } else {
                *next_mask = *limit;
            }
        }
        Some(())
    }

    fn attach_bitset_powerset_exclude_set(&mut self, iter: u8, orig: u8) -> Option<()> {
        let ScalarReg::Bitset64 {
            univ: orig_univ,
            bits: orig_bits,
        } = self.scratch.regs.get(orig)
        else {
            return None;
        };
        let IterState::BitsetPowerSet {
            univ,
            elem_bits,
            count,
            identity,
            limit,
            ..
        } = &mut self.scratch.iters[usize::from(iter)]
        else {
            return None;
        };
        if orig_univ != *univ {
            return None;
        }
        let n = usize::from(*count);
        let cur_bits = bitset_from_elem_bits(elem_bits, n, *identity);
        if cur_bits == orig_bits && *limit == (1_u32 << n) {
            *limit -= 1;
        }
        Some(())
    }

    fn attach_bitset_powerset_min_card(
        &mut self,
        iter: u8,
        src: u8,
        half_plus_one: bool,
    ) -> Option<()> {
        let mc = if half_plus_one {
            let ScalarReg::Bitset64 { bits, .. } = self.scratch.regs.get(src) else {
                return None;
            };
            u8::try_from(bits.count_ones() / 2 + 1).ok()?
        } else {
            let ScalarReg::Int(k) = self.scratch.regs.get(src) else {
                return None;
            };
            u8::try_from(k.clamp(0, 64)).ok()?
        };
        let IterState::BitsetPowerSet {
            count,
            min_card,
            next_mask,
            limit,
            ..
        } = &mut self.scratch.iters[usize::from(iter)]
        else {
            return None;
        };
        *min_card = (*min_card).max(mc);
        if *count < *min_card {
            *next_mask = *limit;
        }
        Some(())
    }

    fn attach_bitset_powerset_hamming1(
        &mut self,
        iter: u8,
        center: u8,
        exclude_center: bool,
    ) -> Option<()> {
        let ScalarReg::Bitset64 {
            univ: cu,
            bits: center_bits,
        } = self.scratch.regs.get(center)
        else {
            return None;
        };
        let IterState::BitsetPowerSet {
            univ,
            elem_bits,
            count,
            min_card,
            req_mask,
            next_mask,
            limit,
            hamming1,
            ..
        } = &mut self.scratch.iters[usize::from(iter)]
        else {
            return None;
        };
        if cu != *univ {
            return None;
        }
        let n = usize::from(*count);
        let mut cur_bits = 0_u64;
        let mut center_pos = 0_u32;
        for (p, &bit) in elem_bits[..n].iter().enumerate() {
            cur_bits |= 1_u64 << bit;
            if ((center_bits >> bit) & 1) != 0 {
                center_pos |= 1_u32 << p;
            }
        }
        match (center_bits & !cur_bits).count_ones() {
            0 => *hamming1 = Some((center_pos, exclude_center, 0)),
            1 => {
                if *next_mask < *limit
                    && (center_pos & *req_mask) == *req_mask
                    && center_pos < *limit
                    && center_pos.count_ones() >= u32::from(*min_card)
                {
                    *req_mask = center_pos;
                    *next_mask = center_pos;
                    *limit = center_pos + 1;
                } else {
                    *next_mask = *limit;
                }
            }
            _ => *next_mask = *limit,
        }
        Some(())
    }

    fn attach_powerset_filter(
        &mut self,
        iter: u8,
        buf: u8,
        univ: u16,
        table_id: u16,
    ) -> Option<()> {
        let u = self.prog.shared.universes.get(usize::from(univ))?;
        let table = *self.prog.bitsets.get(usize::from(table_id))?;
        let mapped = &mut self.scratch.vec_bufs[usize::from(buf)];
        let IterState::PowerSet {
            elems,
            done,
            min_card,
            filter,
            ..
        } = &mut self.scratch.iters[usize::from(iter)]
        else {
            mapped.clear();
            return None;
        };
        if mapped.len() != elems.len() || elems.len() > 64 {
            mapped.clear();
            return None;
        }
        let min_table_card = min_table_popcount(table);
        if table == 0 || elems.len() < usize::from(min_table_card) {
            mapped.clear();
            *done = true;
            return Some(());
        }
        let mut elem_bits = [0_u8; 64];
        for (i, val) in mapped.drain(..).enumerate() {
            let bit = u.bit_of_value(&val, &self.prog.shared.atoms)?;
            if bit >= 6 {
                return None;
            }
            elem_bits[i] = bit;
        }
        *min_card = (*min_card).max(min_table_card);
        *filter = Some(Box::new(DynamicPowersetFilter {
            elem_bits,
            kind: ProjectedPowersetFilter::TruthTable(table),
        }));
        Some(())
    }

    fn attach_proj_powerset_guard(
        &mut self,
        iter: u8,
        buf: u8,
        kind: DynPowersetGuard,
        src: u8,
    ) -> Option<()> {
        let int_arg = match self.scratch.regs.get(src) {
            ScalarReg::Int(k) => k,
            _ => self.mat(src)?.as_int()?,
        };
        let mapped = &mut self.scratch.vec_bufs[usize::from(buf)];
        let IterState::PowerSet {
            elems,
            done,
            min_card,
            filter,
            ..
        } = &mut self.scratch.iters[usize::from(iter)]
        else {
            mapped.clear();
            return None;
        };
        if mapped.len() != elems.len() || elems.len() > 64 {
            mapped.clear();
            return None;
        }
        let (mut min_proj, mut max_proj) = (0_u8, 64_u8);
        match kind {
            DynPowersetGuard::MinCard => apply_dyn_powerset_min_card(int_arg, &mut min_proj, done)?,
            DynPowersetGuard::MaxCard => apply_dyn_powerset_max_card(int_arg, &mut max_proj, done)?,
            DynPowersetGuard::ExactCard => {
                apply_dyn_powerset_min_card(int_arg, &mut min_proj, done)?;
                apply_dyn_powerset_max_card(int_arg, &mut max_proj, done)?;
            }
            _ => {
                mapped.clear();
                return None;
            }
        }
        let (elem_bits, distinct_len) = dedup_projected_attrs(mapped, self.native)?;
        if distinct_len < usize::from(min_proj) || min_proj > max_proj {
            *done = true;
            return Some(());
        }
        *min_card = (*min_card).max(min_proj);
        *filter = Some(Box::new(DynamicPowersetFilter {
            elem_bits,
            kind: ProjectedPowersetFilter::CardBounds { min_proj, max_proj },
        }));
        Some(())
    }

    fn read_dyn_powerset_guard_arg(
        &mut self,
        kind: DynPowersetGuard,
        src: u8,
    ) -> Option<(Option<Value>, Option<i32>)> {
        let is_card = matches!(kind, DynPowersetGuard::MinCard | DynPowersetGuard::MaxCard);
        let val = if is_card || kind == DynPowersetGuard::ExcludeFull {
            None
        } else {
            Some(self.mat(src)?)
        };
        let int_arg = if is_card {
            Some(match self.scratch.regs.get(src) {
                ScalarReg::Int(k) => k,
                _ => self.mat(src)?.as_int()?,
            })
        } else {
            None
        };
        Some((val, int_arg))
    }

    fn attach_dyn_powerset_guard(
        &mut self,
        iter: u8,
        kind: DynPowersetGuard,
        src: u8,
    ) -> Option<()> {
        let (val, int_arg) = self.read_dyn_powerset_guard_arg(kind, src)?;
        let IterState::PowerSet {
            elems,
            req_mask,
            free_mask,
            done,
            min_card,
            max_card,
            exclude_full,
            hamming1,
            ..
        } = &mut self.scratch.iters[usize::from(iter)]
        else {
            return None;
        };
        match kind {
            DynPowersetGuard::ExcludeFull => *exclude_full = true,
            DynPowersetGuard::MinCard => apply_dyn_powerset_min_card(int_arg?, min_card, done)?,
            DynPowersetGuard::MaxCard => apply_dyn_powerset_max_card(int_arg?, max_card, done)?,
            DynPowersetGuard::MaxSymDiff1 | DynPowersetGuard::MaxSymDiff1Excl => {
                apply_dyn_powerset_hamming1(
                    elems,
                    val.as_ref()?,
                    kind == DynPowersetGuard::MaxSymDiff1Excl,
                    (req_mask, free_mask, done, hamming1),
                    self.native,
                )?;
            }
            _ => apply_dyn_powerset_elem_guard(
                kind,
                elems,
                val.as_ref()?,
                req_mask,
                free_mask,
                done,
                self.native,
            )?,
        }
        let full_mask = powerset_full_mask(elems.len());
        if req_mask.count_ones() > u32::from(*max_card)
            || (*req_mask | *free_mask).count_ones() < u32::from(*min_card)
            || (*exclude_full && *req_mask == full_mask)
        {
            *done = true;
        }
        Some(())
    }

    fn init_powerset_iter(&mut self, src: u8) -> Option<IterState> {
        const MAX_BITSET_POWERSET_ELEMS: usize = 20;
        const MAX_DYNAMIC_POWERSET_ELEMS: usize = 64;
        if let ScalarReg::Bitset64 { univ, bits } = self.scratch.regs.get(src) {
            return init_bitset_powerset_iter(univ, bits, MAX_BITSET_POWERSET_ELEMS);
        }
        let v = self.mat(src)?;
        let elems = if v.is_empty_set() {
            std::sync::Arc::from([])
        } else {
            self.ordered_powerset_elems(&v)?
        };
        if elems.len() > MAX_DYNAMIC_POWERSET_ELEMS {
            return None;
        }
        let full_mask = powerset_full_mask(elems.len());
        Some(IterState::PowerSet {
            elems,
            req_mask: 0,
            free_mask: full_mask,
            next_sub: 0,
            done: false,
            min_card: 0,
            max_card: 64,
            exclude_full: false,
            hamming1: None,
            filter: None,
        })
    }

    fn ordered_powerset_elems(&mut self, v: &Value) -> Option<std::sync::Arc<[Value]>> {
        if let Some(raw) = v.explicit_set_raw() {
            if raw.len() <= 1 {
                return Some(std::sync::Arc::from(raw));
            }
            if let Some(cached) = self
                .scratch
                .update_cache
                .lookup_set_order(self.prog.shared.id, v)
            {
                return Some(cached);
            }
            let ordered: std::sync::Arc<[Value]> = self
                .native
                .enumerate(v, Enumeration::Normalized)
                .ok()?
                .collect();
            self.scratch
                .update_cache
                .store_set_order(self.prog.shared.id, v, &ordered);
            return Some(ordered);
        }
        Some(
            self.native
                .enumerate(v, Enumeration::Normalized)
                .ok()?
                .collect(),
        )
    }

    pub(super) fn step_powerset_next(
        &mut self,
        pc: &mut usize,
        iter: u8,
        dst: u8,
        done: u16,
    ) -> Option<()> {
        match &mut self.scratch.iters[usize::from(iter)] {
            it @ IterState::BitsetPowerSet { .. } => {
                if let Some((univ, bits)) = next_bitset_powerset_bits(it).ok()? {
                    self.scratch.regs.set_bitset(dst, univ, bits);
                } else {
                    *pc = usize::from(done);
                }
            }
            IterState::PowerSet {
                elems,
                req_mask,
                free_mask,
                next_sub,
                done: iter_done,
                min_card,
                max_card,
                exclude_full,
                hamming1,
                filter,
            } => {
                let full_mask = powerset_full_mask(elems.len());
                let matched = advance_dynamic_powerset_mask(
                    (elems.len(), *req_mask, *free_mask),
                    next_sub,
                    iter_done,
                    (*min_card, *max_card, *exclude_full, full_mask),
                    hamming1.as_mut(),
                    filter.as_deref(),
                )
                .ok()?;
                if let Some(mask) = matched {
                    let set = materialize_powerset_subset(
                        elems,
                        mask,
                        self.prog.shared.id,
                        &mut self.scratch.update_cache,
                    )?;
                    self.scratch.regs.set_boxed(dst, set);
                } else {
                    *pc = usize::from(done);
                }
            }
            _ => return None,
        }
        Some(())
    }
}
