use diodor_search::{StateId, StatePacker as _};

use super::dict::{SlotDict, value_hash};
use super::frontier_cols::FRONTIER_DICT_EARLY_SPILL_CARDINALITY;
use super::hybrid::HybridFrontierChunk;
use super::*;

#[test]
fn worker_dict_cache_isolates_small_slots_and_preserves_sharing_for_large_slots() {
    let mut dict = SlotDict::default();
    for i in 0_u32..16 {
        let val = Value::string(format!("v{i}"));
        let id = dict.intern(0, &val);
        assert_eq!(id, i);
    }
    let mut cache = WorkerDictCache::new();
    cache.prepare(99, 1);

    // Low-cardinality slot (<= 256): isolated per worker and reused across calls.
    let id_small = 7_u32;
    let isolated_a = cache.clone_value(0, id_small, &dict);
    let isolated_b = cache.clone_value(0, id_small, &dict);
    assert!(diodor_values::equal_value(&isolated_a, dict.get(id_small)));
    assert!(!dict.get(id_small).ptr_eq(&isolated_a));
    assert!(isolated_a.ptr_eq(&isolated_b));

    // Once the slot dictionary exceeds WORKER_DICT_MAX_SLOT_CARDINALITY,
    // cache entries are cleared and cloning preserves structural sharing.
    for i in 16_u32..300 {
        let val = Value::string(format!("v{i}"));
        let id = dict.intern(0, &val);
        assert_eq!(id, i);
    }
    let id_large = 280_u32;
    let shared_a = cache.clone_value(0, id_large, &dict);
    assert!(diodor_values::equal_value(&shared_a, dict.get(id_large)));
    assert!(dict.get(id_large).ptr_eq(&shared_a));
    assert!(cache.slots[0].is_empty());
}

#[test]
fn append_packed_batch_supports_u16_and_u32_rows() {
    let mut packer_u16 = FramePacker::new(2, vec![None]);
    packer_u16.rows.widen_to_u16();
    let ok = packer_u16.append_packed_u8_batch(3, 2, &|idx, dst| {
        assert_eq!(dst.len(), 4);
        let a = u16::try_from(300 + idx).unwrap_or(0);
        let b = u16::try_from(400 + idx).unwrap_or(0);
        dst[0..2].copy_from_slice(&a.to_le_bytes());
        dst[2..4].copy_from_slice(&b.to_le_bytes());
        (StateId::from_index(idx), 0)
    });
    assert!(ok);
    assert_eq!(packer_u16.len(), 3);
    assert_eq!(packer_u16.rows.get(0), 300);
    assert_eq!(packer_u16.rows.get(1), 400);
    assert_eq!(packer_u16.rows.get(4), 302);
    assert_eq!(packer_u16.rows.get(5), 402);
    assert_eq!(packer_u16.depth(StateId::from_index(2)), 2);

    let mut packer_u32 = FramePacker::new(2, vec![None]);
    packer_u32.rows.widen_to_u32();
    let ok32 = packer_u32.append_packed_u8_batch(2, 3, &|idx, dst| {
        assert_eq!(dst.len(), 8);
        let a = 70_000_u32 + u32::try_from(idx).unwrap_or(0);
        let b = 80_000_u32 + u32::try_from(idx).unwrap_or(0);
        dst[0..4].copy_from_slice(&a.to_le_bytes());
        dst[4..8].copy_from_slice(&b.to_le_bytes());
        (StateId::from_index(idx), 0)
    });
    assert!(ok32);
    assert_eq!(packer_u32.len(), 2);
    assert_eq!(packer_u32.rows.get(0), 70_000);
    assert_eq!(packer_u32.rows.get(1), 80_000);
    assert_eq!(packer_u32.rows.get(2), 70_001);
    assert_eq!(packer_u32.rows.get(3), 80_001);
    assert_eq!(packer_u32.depth(StateId::from_index(1)), 3);
}

#[test]
fn replace_frontier_keeps_small_slots_u8_and_spills_large_slots_to_rolling_raw() {
    let init_expr =
        diodor_syntax::parse_expression("a = 0 /\\ b = \"b0\"").expect("parse init expr");
    let env = diodor_eval::Environment::new(State::new()).with_variables(["a", "b"]);
    let rel = diodor_eval::relation::Relation::new(diodor_values::Native::utf16());
    let mut template = None;
    assert!(
        rel.init(
            diodor_eval::relation::Invocation::Expression {
                name: "Init",
                expression: &init_expr,
            },
            diodor_eval::Context::new(&env, &State::new()),
            |ev| {
                if let diodor_eval::relation::Event::Candidate(c) = ev {
                    template = Some(c.state.clone());
                }
                std::ops::ControlFlow::Break(())
            },
        )
        .expect("init template")
        .is_break()
    );
    let template = template.expect("compact template state");
    let make_state = |a: i32, b: usize| {
        template.with_compact_slots([Some(Value::int(a)), Some(Value::string(format!("b{b}")))])
    };
    let mut packer = FramePacker::new(2, Vec::new());

    // Layer 1: both slots <= 256 -> packed as u8, copy_row_u8 succeeds.
    let layer1: Vec<(Option<StateId>, State)> = (0_usize..10)
        .map(|i| (None, make_state(i32::try_from(i % 3).unwrap_or(0), i)))
        .collect();
    assert_eq!(packer.replace_frontier(layer1).ok(), Some(10));
    let mut row_u8 = [0_u8; 4];
    assert!(
        packer
            .copy_row_u8(StateId::from_index(0), &mut row_u8)
            .is_some()
    );
    assert!(!packer.has_raw_slot);

    // Layer 2: slot 1 has 300 values (> 256, <= 32_768) -> widens frontier
    // to u16 without spilling slot 1 to raw.
    let layer2: Vec<(Option<StateId>, State)> = (0_usize..300)
        .map(|i| (None, make_state(i32::try_from(i % 3).unwrap_or(0), i)))
        .collect();
    assert_eq!(packer.replace_frontier(layer2).ok(), Some(300));
    assert!(!packer.has_raw_slot);
    assert!(packer.is_u16_rows());
    assert_eq!(
        packer.copy_row_u8(StateId::from_index(0), &mut row_u8),
        Some((packer.id(), 2))
    );
    let mut row_u16 = [0_u16; 4];
    assert_eq!(
        packer.copy_row_u8(StateId::from_index(299), &mut row_u8),
        None
    );
    assert_eq!(
        packer.copy_row_u16(StateId::from_index(299), &mut row_u16),
        Some((packer.id(), 2))
    );
    assert!(row_u16[1] >= 256);

    // Layer 3: slot 1 exceeds early-spill / max cardinality -> spills
    // slot 1 to rolling raw column while slot 0 stays packed.
    let spill_count = FRONTIER_DICT_EARLY_SPILL_CARDINALITY + 600;
    let layer3: Vec<(Option<StateId>, State)> = (0_usize..spill_count)
        .map(|i| (None, make_state(i32::try_from(i % 3).unwrap_or(0), i)))
        .collect();
    assert_eq!(packer.replace_frontier(layer3).ok(), Some(spill_count));
    assert!(packer.has_raw_slot);
    assert!(!packer.raw_slot[0]);
    assert!(packer.raw_slot[1]);
    assert!(packer.dicts[1].values.is_empty());
    assert_eq!(
        packer.copy_row_u8(StateId::from_index(0), &mut row_u8),
        Some((packer.id(), 1))
    );

    // Verify decode_into_with_hashes on both isolate_arcs=false and isolate_arcs=true.
    for isolate in [false, true] {
        let mut prev_row = Vec::new();
        let mut slot_hashes = Vec::new();
        let mut total_hash = 0_u64;
        let mut buf = None;
        for idx in [0_usize, 1, 299] {
            let (decoded, hashes_valid) = packer.decode_into_with_hashes(
                StateId::from_index(idx),
                &mut prev_row,
                &mut slot_hashes,
                &mut total_hash,
                &mut buf,
                isolate,
            );
            assert!(!hashes_valid);
            let slots = decoded.compact_slots().expect("compact slots");
            let expected_a = i32::try_from(idx % 3).expect("fits i32");
            let expected_b = Value::string(format!("b{idx}"));
            assert_eq!(slots[0].as_ref().and_then(Value::as_int), Some(expected_a));
            assert!(diodor_values::equal_value(
                slots[1].as_ref().expect("slot 1"),
                &expected_b
            ));
        }
    }

    // Empty frontier clears rows and raw columns.
    assert_eq!(packer.replace_frontier(Vec::new()).ok(), Some(0));
    assert!(packer.raw_cols.iter().all(Vec::is_empty));
}

#[test]
fn sparse_frontier_patches_materialize_with_widening_and_raw_spill() {
    let init_expr =
        diodor_syntax::parse_expression("a = 0 /\\ b = \"b0\"").expect("parse init expr");
    let env = diodor_eval::Environment::new(State::new()).with_variables(["a", "b"]);
    let rel = diodor_eval::relation::Relation::new(diodor_values::Native::utf16());
    let mut template = None;
    assert!(
        rel.init(
            diodor_eval::relation::Invocation::Expression {
                name: "Init",
                expression: &init_expr,
            },
            diodor_eval::Context::new(&env, &State::new()),
            |ev| {
                if let diodor_eval::relation::Event::Candidate(c) = ev {
                    template = Some(c.state.clone());
                }
                std::ops::ControlFlow::Break(())
            },
        )
        .expect("init template")
        .is_break()
    );
    let template = template.expect("compact template state");
    let make_state = |a: i32, b: usize| {
        template.with_compact_slots([Some(Value::int(a)), Some(Value::string(format!("b{b}")))])
    };
    let mut packer = FramePacker::new(2, Vec::new());

    // Seed parent layer (3 rows, u8 packed).
    let seed: Vec<(Option<StateId>, State)> = (0_usize..3)
        .map(|i| (None, make_state(i32::try_from(i).unwrap_or(0), i)))
        .collect();
    assert_eq!(packer.replace_frontier(seed).ok(), Some(3));

    // Layer 2 via sparse patches: widen slot 1 to u16 (> 256 values) while
    // leaving slot 0 unchanged from parent_id.
    let mut chunk_slot: Option<Box<dyn std::any::Any + Send>> = None;
    let parent_slots = [Some(Value::int(1)), Some(Value::string("b1"))];
    for i in 0_usize..300 {
        let val = Value::string(format!("s{i}"));
        let h = value_hash(&val);
        HybridFrontierChunk::push_sparse_patch(
            &mut chunk_slot,
            StateId::from_index(i % 3),
            &parent_slots,
            &[(1, val)],
            (1, h),
        );
    }
    let chunk = chunk_slot.expect("sparse chunk");
    assert_eq!(
        packer
            .replace_frontier_hybrid(Vec::new(), vec![chunk], Vec::new())
            .ok(),
        Some(300)
    );
    assert!(packer.is_u16_rows());
    assert!(!packer.has_raw_slot);
    let decoded = packer.decode(StateId::from_index(299));
    let slots = decoded.compact_slots().expect("slots");
    assert_eq!(slots[0].as_ref().and_then(Value::as_int), Some(2));
    assert_eq!(slots[1].as_ref().and_then(Value::as_str), Some("s299"));

    // Layer 3 via sparse patches: spill slot 1 to raw while copying slot 0
    // from parent rows.
    let mut spill_slot: Option<Box<dyn std::any::Any + Send>> = None;
    let spill_count = FRONTIER_DICT_EARLY_SPILL_CARDINALITY + 600;
    for i in 0_usize..spill_count {
        let val = Value::string(format!("r{i}"));
        HybridFrontierChunk::push_sparse_patch(
            &mut spill_slot,
            StateId::from_index(i % 300),
            &parent_slots,
            &[(1, val)],
            (usize::MAX, 0),
        );
    }
    let spill_chunk = spill_slot.expect("spill chunk");
    assert_eq!(
        packer
            .replace_frontier_hybrid(Vec::new(), vec![spill_chunk], Vec::new())
            .ok(),
        Some(spill_count)
    );
    assert!(packer.has_raw_slot);
    assert!(!packer.raw_slot[0]);
    assert!(packer.raw_slot[1]);
    let decoded_spill = packer.decode(StateId::from_index(spill_count - 1));
    let s_slots = decoded_spill.compact_slots().expect("slots");
    let expected_a = i32::try_from(((spill_count - 1) % 300) % 3).unwrap_or(0);
    assert_eq!(
        s_slots[0].as_ref().and_then(Value::as_int),
        Some(expected_a)
    );
    assert_eq!(
        s_slots[1].as_ref().and_then(Value::as_str),
        Some(format!("r{}", spill_count - 1).as_str())
    );
}

#[test]
fn replace_frontier_chunked_reads_across_chunks_and_feeds_tail_layer() {
    let init_expr = diodor_syntax::parse_expression("a = 0 /\\ b = 0").expect("parse init expr");
    let env = diodor_eval::Environment::new(State::new()).with_variables(["a", "b"]);
    let rel = diodor_eval::relation::Relation::new(diodor_values::Native::utf16());
    let mut template = None;
    assert!(
        rel.init(
            diodor_eval::relation::Invocation::Expression {
                name: "Init",
                expression: &init_expr,
            },
            diodor_eval::Context::new(&env, &State::new()),
            |ev| {
                if let diodor_eval::relation::Event::Candidate(c) = ev {
                    template = Some(c.state.clone());
                }
                std::ops::ControlFlow::Break(())
            },
        )
        .expect("init template")
        .is_break()
    );
    let template = template.expect("compact template");
    let make_state =
        |a: i32, b: i32| template.with_compact_slots([Some(Value::int(a)), Some(Value::int(b))]);
    let mut packer = FramePacker::new(2, Vec::new());
    let seed: Vec<(Option<StateId>, State)> =
        (0_i32..300).map(|i| (None, make_state(i % 4, i))).collect();
    assert_eq!(packer.replace_frontier(seed).ok(), Some(300));
    assert!(packer.is_u16_rows());

    // Replace with two u8 chunks + one u16 chunk without copying.
    let c1 = vec![0_u8, 1, 1, 2];
    let c2 = vec![2_u8, 3];
    let c3 = vec![3_u16, 299];
    assert_eq!(
        packer
            .replace_frontier_chunked(vec![c1, c2], vec![c3], Vec::new(), Vec::new())
            .ok(),
        Some(4)
    );
    assert_eq!(packer.frontier_chunks.len(), 3);
    assert!(packer.is_u16_rows());
    assert_eq!(
        packer.row_u8_slice(StateId::from_index(0)),
        Some(&[0, 1][..])
    );
    assert_eq!(
        packer.row_u8_slice(StateId::from_index(2)),
        Some(&[2, 3][..])
    );
    assert_eq!(
        packer.row_u16_slice(StateId::from_index(3)),
        Some(&[3, 299][..])
    );
    let d3 = packer.decode(StateId::from_index(3));
    let s3 = d3.compact_slots().expect("slots");
    assert_eq!(s3[0].as_ref().and_then(Value::as_int), Some(3));
    assert_eq!(s3[1].as_ref().and_then(Value::as_int), Some(299));

    // Subsequent layer with unpacked tail referencing a parent in the chunked frontier.
    let child = make_state(3, 305);
    assert_eq!(
        packer
            .replace_frontier_chunked(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![(Some(StateId::from_index(3)), child)],
            )
            .ok(),
        Some(1)
    );
    assert!(packer.frontier_chunks.is_empty());
    let d0 = packer.decode(StateId::from_index(0));
    let s0 = d0.compact_slots().expect("slots");
    assert_eq!(s0[0].as_ref().and_then(Value::as_int), Some(3));
    assert_eq!(s0[1].as_ref().and_then(Value::as_int), Some(305));
}

#[test]
fn replace_frontier_chunked_keeps_prefix_chunks_with_tail() {
    let init_expr = diodor_syntax::parse_expression("a = 0 /\\ b = 0").expect("parse init expr");
    let env = diodor_eval::Environment::new(State::new()).with_variables(["a", "b"]);
    let rel = diodor_eval::relation::Relation::new(diodor_values::Native::utf16());
    let mut template = None;
    assert!(
        rel.init(
            diodor_eval::relation::Invocation::Expression {
                name: "Init",
                expression: &init_expr,
            },
            diodor_eval::Context::new(&env, &State::new()),
            |ev| {
                if let diodor_eval::relation::Event::Candidate(c) = ev {
                    template = Some(c.state.clone());
                }
                std::ops::ControlFlow::Break(())
            },
        )
        .expect("init template")
        .is_break()
    );
    let template = template.expect("compact template");
    let make_state =
        |a: i32, b: i32| template.with_compact_slots([Some(Value::int(a)), Some(Value::int(b))]);
    let mut packer = FramePacker::new(2, Vec::new());
    let seed: Vec<(Option<StateId>, State)> =
        (0_i32..300).map(|i| (None, make_state(i % 4, i))).collect();
    assert_eq!(packer.replace_frontier(seed).ok(), Some(300));

    let p1 = vec![0_u8, 1, 1, 2];
    let p2 = vec![2_u16, 299];
    let tail_state = make_state(3, 306);
    assert_eq!(
        packer
            .replace_frontier_chunked(
                vec![p1],
                vec![p2],
                Vec::new(),
                vec![(Some(StateId::from_index(0)), tail_state)],
            )
            .ok(),
        Some(4)
    );
    assert_eq!(packer.frontier_chunks.len(), 3);
    assert_eq!(
        packer.row_u8_slice(StateId::from_index(0)),
        Some(&[0, 1][..])
    );
    assert_eq!(
        packer.row_u16_slice(StateId::from_index(2)),
        Some(&[2, 299][..])
    );
    let d_tail = packer.decode(StateId::from_index(3));
    let s_tail = d_tail.compact_slots().expect("slots");
    assert_eq!(s_tail[0].as_ref().and_then(Value::as_int), Some(3));
    assert_eq!(s_tail[1].as_ref().and_then(Value::as_int), Some(306));
}
