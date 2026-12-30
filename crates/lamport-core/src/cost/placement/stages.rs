//! Reuse matching stage subproblems across a process. Search still prices the
//! split, computes step times and selects feasible plans on every call.

use super::{Fractions, LayerTerms, Mode, PlacementContext, StageSolution};
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, LazyLock, Mutex};

pub(super) static STAGES: LazyLock<Stages> = LazyLock::new(Stages::default);

/// Whether to reuse plan results and matching placement subproblems.
pub fn plan_cache_enabled() -> bool {
    std::env::var_os("LAMPORT_PLAN_CACHE").is_none_or(|v| v != "0")
}

/// Release capacity bounds and completed stage solves in this process.
/// A concurrent search can refill the table.
pub fn clear_stage_cache() {
    for shard in &STAGES.shards {
        let mut entries = shard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old = std::mem::take(&mut *entries);
        drop(entries);
        drop(old);
    }
}

#[derive(Debug, Hash, PartialEq, Eq)]
pub(super) struct Stage {
    // Changing the test solver must trigger a fresh solve for the
    // alternate-path oracle, even when it shares a cost model.
    #[cfg(test)]
    strategy: (bool, i32),
    names: Arc<[String]>,
    words: Vec<u64>,
}

#[derive(Debug, Clone)]
pub(super) enum Answer {
    Bound(f64),
    Placed(Arc<StageSolution>),
}

#[derive(Debug, Default)]
struct Entries {
    items: HashMap<u64, (Stage, Answer, bool)>,
    order: VecDeque<(u64, usize)>,
    cells: usize,
}

// Keep table operations local to one shard. A solver runs outside all
// locks, even when evaluating another key in this same shard.
const SHARDS: usize = 16;
// Use one storage budget per shard. Counting entries separately can evict
// an expensive placement while small scalar bounds leave most space free.
// Charges are in 64-bit words, not a measurement of allocator overhead.
const LIMIT: usize = 8_192;
const ENTRY: usize = (size_of::<(u64, (Stage, Answer, bool))>() + size_of::<(u64, usize)>())
    .div_ceil(size_of::<u64>());

#[derive(Debug, Default)]
pub(super) struct Stages {
    index: RandomState,
    shards: [Mutex<Entries>; SHARDS],
}

impl Stages {
    fn shard(&self, hash: u64) -> &Mutex<Entries> {
        &self.shards[usize::from(hash.to_le_bytes()[0]) % SHARDS]
    }

    pub(super) fn get(&self, key: &Stage) -> Option<Answer> {
        if !plan_cache_enabled() {
            return None;
        }
        let hash = self.index.hash_one(key);
        let mut entries = self.shard(hash).lock().ok()?;
        let (stored, answer, seen) = entries.items.get_mut(&hash)?;
        // A fingerprint only selects the candidate. Equality includes
        // every coefficient, including the bits of signed zeros.
        if stored != key {
            return None;
        }
        *seen = true;
        Some(answer.clone())
    }

    pub(super) fn put(&self, key: Stage, result: Answer) {
        if !plan_cache_enabled() {
            return;
        }
        let extra = match &result {
            Answer::Bound(x) if x.is_finite() => 0,
            Answer::Placed(sol) if sol.gap == 0.0 && sol.obj_us.is_finite() => sol
                .layers
                .patterns
                .capacity()
                .saturating_mul(size_of::<[Fractions; 3]>().div_ceil(8))
                .saturating_add(sol.layers.order.capacity())
                .saturating_add(size_of::<StageSolution>().div_ceil(8)),
            _ => return,
        };
        let mut cells = ENTRY
            .saturating_add(key.words.capacity())
            .saturating_add(extra);
        let mut charge = |name: &String| {
            cells = cells.saturating_add(4 + name.capacity().div_ceil(8));
        };
        key.names.iter().for_each(&mut charge);
        if let Answer::Placed(sol) = &result {
            for distribution in sol
                .layers
                .patterns
                .iter()
                .flatten()
                .chain(sol.emb.iter())
                .chain(sol.head.iter())
                .chain(sol.draft.iter())
            {
                distribution.keys().for_each(&mut charge);
            }
        }
        if cells > LIMIT {
            return;
        }
        let hash = self.index.hash_one(&key);
        let Ok(mut entries) = self.shard(hash).lock() else {
            return;
        };
        if entries.items.contains_key(&hash) {
            return;
        }
        // Second-chance replacement. A scan across many new splits should
        // not drop the entire working set on the first capacity miss.
        while entries.cells + cells > LIMIT {
            let Some((old, size)) = entries.order.pop_front() else {
                return;
            };
            if entries
                .items
                .get_mut(&old)
                .is_some_and(|(_, _, used)| std::mem::take(used))
            {
                entries.order.push_back((old, size));
            } else {
                entries.items.remove(&old);
                entries.cells -= size;
            }
        }
        entries.order.push_back((hash, cells));
        entries.cells += cells;
        entries.items.insert(hash, (key, result, false));
    }
}

fn layer(words: &mut Vec<u64>, t: &LayerTerms) {
    words.extend(t.stored.map(f64::to_bits));
    words.extend(t.read.map(f64::to_bits));
    words.push(t.t_comp.to_bits());
}

impl PlacementContext<'_, '_> {
    /// All values used by capacity_lower_bound, including effective path
    /// rates after shared-node limits and the stage-constant contributions.
    /// The leading tag cannot be produced by either solver key (0 or 1).
    pub(super) fn capacity_signature(
        &self,
        sizes: &[u32],
        all_bw_up: f64,
        weights_bound: bool,
        path_bw: &[f64],
    ) -> Stage {
        let mut v = Vec::with_capacity(
            12 + 4 * self.tiers.len()
                + path_bw.len()
                + 8 * self.type_terms.len()
                + self.layer_types.len()
                + sizes.len(),
        );
        v.extend([
            2,
            u64::from(self.tied_shared),
            u64::from(weights_bound),
            all_bw_up.to_bits(),
            self.head_bytes.to_bits(),
            self.emb_bytes.to_bits(),
            self.head_comp.to_bits(),
            self.norms.embedding.to_bits(),
            self.norms.head.to_bits(),
            path_bw.len() as u64,
            self.type_terms.len() as u64,
            sizes.len() as u64,
        ]);
        for (i, &tier) in self.tier_path.iter().enumerate() {
            v.extend([
                tier as u64,
                self.tier_limits[i].to_bits(),
                self.tier_hi[i][0].to_bits(),
                self.tier_hi[i][2].to_bits(),
            ]);
        }
        v.extend(path_bw.iter().map(|x| x.to_bits()));
        for t in &self.type_terms {
            layer(&mut v, t);
            v.push(t.t_const.to_bits());
        }
        v.extend(sizes.iter().map(|&n| u64::from(n)));
        v.extend(self.layer_types.iter().map(|&i| i as u64));
        Stage {
            #[cfg(test)]
            strategy: super::TEST_SOLVER_PATH.with(std::cell::Cell::get),
            names: Arc::clone(&self.tiers),
            words: v,
        }
    }

    /// Key the actual stage coefficients, including the order in which the
    /// solver receives types. Communication and constants are added later.
    pub(super) fn stage_signature(
        &self,
        types: &[usize],
        emb: bool,
        head: bool,
        bound: bool,
    ) -> Stage {
        // The header and the lengths of all variable sections are part
        // of the key. Share tier names across the stages of this context.
        let mut v = Vec::with_capacity(
            15 + 9 * self.tiers.len()
                + self.path_lat_us.len()
                + 2 * self.node_tiers.len()
                + self.node_tiers.iter().map(Vec::len).sum::<usize>()
                + 7 * (self.type_terms.len() + usize::from(self.drafter.is_some()))
                + types.len(),
        );
        v.extend([
            u64::from(bound),
            u64::from(emb),
            u64::from(head),
            u64::from(matches!(self.mode, Mode::Engine)),
            u64::from(self.tied_shared),
            self.tiers.len() as u64,
            self.path_lat_us.len() as u64,
            self.node_tiers.len() as u64,
            self.type_terms.len() as u64,
            self.first_slow_path.map_or(u64::MAX, |p| p as u64),
            self.head_bytes.to_bits(),
            self.emb_bytes.to_bits(),
            self.head_comp.to_bits(),
            self.spec_k.to_bits(),
        ]);
        v.extend(self.tier_path.iter().map(|&i| i as u64));
        for xs in [
            &self.tier_limits,
            &self.weight_hi,
            &self.path_lat_us,
            &self.node_k_us,
        ] {
            v.extend(xs.iter().map(|x| x.to_bits()));
        }
        for a in self.tier_read_cost.iter().chain(&self.tier_hi) {
            v.extend(a.map(f64::to_bits));
        }
        for tiers in &self.node_tiers {
            v.push(tiers.len() as u64);
            v.extend(tiers.iter().map(|&i| i as u64));
        }
        for terms in &self.type_terms {
            layer(&mut v, terms);
        }
        if let Some((terms, own_head)) = &self.drafter {
            v.push(1 + u64::from(*own_head));
            layer(&mut v, terms);
        } else {
            v.push(0);
        }
        v.extend(types.iter().map(|&i| i as u64));
        Stage {
            #[cfg(test)]
            strategy: super::TEST_SOLVER_PATH.with(std::cell::Cell::get),
            names: Arc::clone(&self.tiers),
            words: v,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u64) -> Stage {
        Stage {
            names: Arc::default(),
            words: vec![id],
            strategy: (false, 0),
        }
    }

    #[test]
    fn only_finite_bounds_survive_and_storage_is_bounded() {
        let table = Stages::default();
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            table.put(key(0), Answer::Bound(v));
            assert!(table.get(&key(0)).is_none());
        }
        let mut big = key(1);
        big.words.resize(65_537, 0);
        table.put(big, Answer::Bound(1.0));
        assert!(
            table
                .shards
                .iter()
                .all(|s| s.lock().unwrap().items.is_empty())
        );
        for i in 0..16_384 {
            table.put(key(i), Answer::Bound(1.0));
        }
        for shard in &table.shards {
            let entries = shard.lock().unwrap();
            assert!(entries.cells <= LIMIT);
            assert!(entries.items.len() <= LIMIT / ENTRY);
            assert_eq!(entries.items.len(), entries.order.len());
            assert_eq!(
                entries.cells,
                entries.order.iter().map(|v| v.1).sum::<usize>()
            );
        }
        if plan_cache_enabled() {
            assert!(matches!(table.get(&key(16383)), Some(Answer::Bound(_))));
        }
    }

    #[test]
    fn a_shared_fingerprint_does_not_establish_equality() {
        let table = Stages::default();
        let id = table.index.hash_one(key(3));
        table
            .shard(id)
            .lock()
            .unwrap()
            .items
            .insert(id, (key(4), Answer::Bound(1.0), false));
        assert!(table.get(&key(3)).is_none());
    }
}
