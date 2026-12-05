use std::collections::BTreeMap;
use std::ops::Bound::Excluded;
use std::rc::Rc;

use bloq_circuit::{BodyId, CoordCircuit, Op};
use bloq_graph::BlockGraph;
use bloq_ir::lowering::{NodeTemplateInstanceMergeError, PredicateAnalysis, TemplateInstance};
use bloq_ir::{
    Bloq, BloqNode, BloqNodeId, BloqValidationError, NodeProvenance, SubGraph, TemplateId, ValueRef,
};
use glam::IVec2;

use crate::CompileError;

/// Validate same-round physical-qubit ownership in `bloq`.
///
/// The check compares two nodes of one layer by the index of each round from
/// the start of its node: round `r` of one node against round `r` of the
/// other. Two nodes may share a physical qubit
/// when they never use it in the same round, or when their predicates are
/// mutually exclusive. A round is the span of moments up to the one in which
/// the node measures (and the moment boundary after it), so a template without
/// a measurement is one round. A region node reports its whole footprint as
/// one round, because the timing of its body nodes is not fixed. Layer
/// footprints decide which pairs to compare; only a pair that overlaps in a
/// round is refused. Validation runs at every graph level, so nodes inside
/// RUS retry bodies are covered. Each
/// level is checked in isolation: separate `SubGraph`s never cross-check, which
/// is exactly the intended semantics — a region reports its whole footprint as
/// one node at the parent level, and each body has its own execution scope.
/// The `source` graph is not read: the check looks at `bloq` alone, and a
/// source block no longer exempts a pair of nodes. The parameter stays so
/// that the signature does not change.
///
/// # Errors
///
/// Returns [`CompileError::OverlappingNodeQubit`] for the first qubit that two
/// nodes use in the same round. The cost is linear in the number of operations
/// of the nodes whose footprints overlap, plus the footprint pass of the
/// layer check.
pub fn validate_bloq_qubit_layout_for_source(
    bloq: &Bloq,
    _source: &BlockGraph,
) -> Result<(), CompileError> {
    validate_bloq_qubit_layout_with_limits(bloq, bloq_utils::boolean::BooleanLimits::DEFAULT)
}

pub(crate) fn validate_bloq_qubit_layout_with_limits(
    bloq: &Bloq,
    limits: bloq_utils::boolean::BooleanLimits,
) -> Result<(), CompileError> {
    let mut template_runs = crate::FxMap::default();
    for (path, level) in bloq.levels() {
        // Inside a region body, same-layer nodes may legitimately share a
        // physical footprint when they are temporally *sequential* rather than
        // concurrent — a T block's cultivation and escape stages sit at the same
        // layer and qubits, joined by a temporal seam edge. So bodies skip pairs
        // with a directed path between them and flag only genuinely concurrent
        // (no path either way) same-layer overlaps. Top-level nodes on different
        // layers share qubits through the order edges of the occupancy pass.
        let skip_sequential = !path.segments().is_empty();
        validate_level_qubit_layout(bloq, level, skip_sequential, limits, &mut template_runs)?;
    }
    Ok(())
}

/// Runs the same-layer overlap check within a single graph level. When
/// `skip_sequential` is set (region bodies), pairs joined by a directed path are
/// exempt because they occupy the shared footprint at different times.
fn validate_level_qubit_layout(
    bloq: &Bloq,
    level: &SubGraph,
    skip_sequential: bool,
    limits: bloq_utils::boolean::BooleanLimits,
    template_runs: &mut crate::FxMap<TemplateId, Vec<QubitRun>>,
) -> Result<(), CompileError> {
    let mut layers = BTreeMap::<_, Vec<_>>::new();
    let mut guarded = false;
    for (id, node) in level.nodes() {
        if node.try_quantum().is_none() && node.try_region().is_none() {
            continue;
        }
        guarded |= node.activation.is_some()
            || node
                .try_quantum()
                .is_some_and(|quantum| !quantum.guards.is_empty());
        layers.entry(node.layer()).or_default().push((id, node));
    }
    if guarded && !level.is_acyclic() {
        return Err(BloqValidationError::CyclicGraph.into());
    }
    let mut predicates = PredicateAnalysis::with_limits(level, limits);
    let mut sequential_pairs = crate::FxMap::default();
    let mut scratch = level.path_scratch();
    let mut rounds = RoundTables::default();
    for nodes in layers.values() {
        let mut users = crate::FxMap::<UserKey, UserPlacements>::default();
        let mut clashes = crate::FxMap::<(UserKey, UserKey), Option<(IVec2, u32)>>::default();
        // One interval index per row and x parity. A stride-2 run stays one
        // interval regardless of code distance.
        let mut occupied = crate::FxMap::<(i32, i32), BTreeMap<i64, OccupiedRun>>::default();
        for &(right_id, right) in nodes {
            let footprints = guarded_footprints(bloq, level, right_id, right, template_runs)?;
            for footprint in &footprints {
                users.insert(
                    (right_id, footprint.guard),
                    UserPlacements {
                        placements: Rc::clone(&footprint.placements),
                        opaque: footprint.opaque,
                    },
                );
            }
            let mut conflict = None;
            for footprint in &footprints {
                for run in &footprint.runs {
                    let Some(row) = occupied.get(&(run.y, run.parity)) else {
                        continue;
                    };
                    let candidates = row
                        .range(..=run.start)
                        .next_back()
                        .into_iter()
                        .chain(row.range((Excluded(run.start), Excluded(run.end))));
                    for (&start, interval) in candidates {
                        if run.start.max(start) >= interval.end {
                            continue;
                        }
                        for &(left_id, left_guard) in &interval.users {
                            let sequential = *sequential_pairs
                                .entry((left_id, right_id))
                                .or_insert_with(|| {
                                    skip_sequential
                                        && (level.has_path_with_scratch(
                                            left_id,
                                            right_id,
                                            &mut scratch,
                                        ) || level.has_path_with_scratch(
                                            right_id,
                                            left_id,
                                            &mut scratch,
                                        ))
                                });
                            if sequential
                                || !predicates
                                    .overlap_values(left_guard, footprint.guard)
                                    .map_err(|source| match source {
                                        NodeTemplateInstanceMergeError::BooleanResource(
                                            resource,
                                        ) => CompileError::from(resource),
                                        source => {
                                            BloqValidationError::InvalidInstanceMergeStructure {
                                                node: right_id,
                                                source,
                                            }
                                            .into()
                                        }
                                    })?
                            {
                                continue;
                            }
                            let pair = ((left_id, left_guard), (right_id, footprint.guard));
                            let clash = match clashes.get(&pair) {
                                Some(clash) => *clash,
                                None => {
                                    let clash = first_round_clash(
                                        bloq,
                                        &mut rounds,
                                        (pair.0, &users[&pair.0]),
                                        (pair.1, &users[&pair.1]),
                                    )?;
                                    clashes.insert(pair, clash);
                                    clash
                                }
                            };
                            let Some((qubit, round)) = clash else {
                                continue;
                            };
                            let key = (left_id.0, qubit.x, qubit.y, round);
                            if conflict.is_none_or(|previous| key < previous) {
                                conflict = Some(key);
                            }
                        }
                    }
                }
            }
            if let Some((left, x, y, round)) = conflict {
                let first = BloqNodeId(left);
                return Err(CompileError::OverlappingNodeQubit {
                    first,
                    second: right_id,
                    first_blocks: block_names(&level[first]),
                    second_blocks: block_names(right),
                    qubit: IVec2::new(x, y),
                    round,
                });
            }
            for footprint in footprints {
                for run in footprint.runs {
                    insert_occupied(
                        occupied.entry((run.y, run.parity)).or_default(),
                        run,
                        (right_id, footprint.guard),
                    );
                }
            }
        }
    }
    Ok(())
}

struct GuardedFootprint {
    guard: Option<ValueRef>,
    runs: Vec<QubitRun>,
    /// The distinct template placements behind `runs`.
    placements: Rc<Vec<Placement>>,
    /// Whether the node's rounds are not fixed relative to its layer.
    opaque: bool,
}

type Placement = (TemplateId, IVec2);
type UserKey = (BloqNodeId, Option<ValueRef>);

struct UserPlacements {
    placements: Rc<Vec<Placement>>,
    opaque: bool,
}

/// Qubits used in each round of a template, sorted and unique within a round.
type RoundQubits = Vec<Vec<IVec2>>;

/// The most unrolled operations one template walk visits. A template past it
/// counts as one round, which is the old whole footprint comparison.
const ROUND_WALK_BUDGET: usize = 1 << 24;

#[derive(Default)]
struct RoundTables {
    templates: crate::FxMap<TemplateId, Rc<RoundQubits>>,
    users: crate::FxMap<(UserKey, bool), Rc<RoundQubits>>,
}

struct RoundWalk {
    rounds: RoundQubits,
    measured: bool,
    budget: usize,
}

impl RoundWalk {
    fn close_round(&mut self) {
        if self.measured {
            self.rounds.push(Vec::new());
            self.measured = false;
        }
    }

    fn current(&mut self) -> &mut Vec<IVec2> {
        self.rounds.last_mut().expect("a walk keeps one open round")
    }

    /// Returns `false` when the body is missing, recursive or past the budget.
    fn walk(&mut self, circuit: &CoordCircuit, body: BodyId, stack: &mut Vec<BodyId>) -> bool {
        if stack.contains(&body) {
            return false;
        }
        let Some(body_ops) = circuit.body(body).map(bloq_circuit::CircuitBody::ops) else {
            return false;
        };
        stack.push(body);
        for step in body_ops {
            if self.budget == 0 {
                return false;
            }
            self.budget -= 1;
            match step {
                Op::Tick => self.close_round(),
                // A repeat is not a moment boundary: only a Tick ends a round,
                // so a measurement followed by a repeat body without a Tick
                // keeps the body's qubits in the measured round.
                Op::Repeat { body, repetitions } => {
                    for _ in 0..*repetitions {
                        if !self.walk(circuit, *body, stack) {
                            return false;
                        }
                    }
                }
                Op::Gate { qubits, .. } => self.current().extend(qubits.iter().copied()),
                Op::Measure { qubits, .. } => {
                    self.current().extend(qubits.iter().copied());
                    self.measured = true;
                }
                Op::MPP { products, .. } => {
                    for product in products {
                        self.current()
                            .extend(product.iter().map(|(coord, _)| *coord));
                    }
                    self.measured = true;
                }
                Op::ConditionalPauli(corrections) => self
                    .current()
                    .extend(corrections.iter().map(|correction| correction.target)),
                // Noise decorates an operation and does not use a qubit itself.
                Op::Depolarize1 { .. } | Op::Depolarize2 { .. } | Op::PauliError { .. } => {}
            }
        }
        stack.pop();
        true
    }
}

/// The qubits a template uses in each of its rounds. A round ends at the first
/// moment boundary after a measurement. A template that cannot be walked is
/// one round holding all its qubits.
fn template_round_qubits(template: &bloq_ir::lowering::BloqTemplate) -> RoundQubits {
    let circuit = &template.circuit;
    let mut walk = RoundWalk {
        rounds: vec![Vec::new()],
        measured: false,
        budget: ROUND_WALK_BUDGET,
    };
    let mut rounds = if walk.walk(circuit, circuit.entry_body(), &mut Vec::new()) {
        walk.rounds
    } else {
        vec![template.qubits().to_vec()]
    };
    rounds.retain(|round| !round.is_empty());
    for round in &mut rounds {
        round.sort_unstable_by_key(|qubit| (qubit.x, qubit.y));
        round.dedup();
    }
    rounds
}

/// The qubits `user` holds in each round, shifted to their placements. With
/// `collapsed` all rounds are one.
fn user_round_qubits(
    bloq: &Bloq,
    tables: &mut RoundTables,
    key: UserKey,
    user: &UserPlacements,
    collapsed: bool,
) -> Result<Rc<RoundQubits>, CompileError> {
    if let Some(rounds) = tables.users.get(&(key, collapsed)) {
        return Ok(Rc::clone(rounds));
    }
    let mut rounds = RoundQubits::new();
    for &(template_id, offset) in user.placements.iter() {
        let Some(template) = bloq.templates().get(template_id) else {
            continue;
        };
        let local = Rc::clone(
            tables
                .templates
                .entry(template_id)
                .or_insert_with(|| Rc::new(template_round_qubits(template))),
        );
        for (index, qubits) in local.iter().enumerate() {
            let index = if collapsed { 0 } else { index };
            if rounds.len() <= index {
                rounds.resize_with(index + 1, Vec::new);
            }
            for &qubit in qubits {
                rounds[index].push(bloq_circuit::checked_translate_coordinate(qubit, offset)?);
            }
        }
    }
    for round in &mut rounds {
        round.sort_unstable_by_key(|qubit| (qubit.x, qubit.y));
        round.dedup();
    }
    let rounds = Rc::new(rounds);
    tables.users.insert((key, collapsed), Rc::clone(&rounds));
    Ok(rounds)
}

/// The least qubit (by x, then y) that both users hold in one round, with the
/// first such round. Rounds are compared by node local index; if either node
/// has no fixed timing, every round counts as one.
///
/// When one node has more rounds than the other, the compiler does not pad
/// the shorter one. For walks, `walking_layer_round_ends` in
/// `lower/physical.rs` adds no rounds, and aligned emission leaves the shorter
/// patch idle beside the longer one. Memory padding from
/// `Bloq::insert_memory_rounds` is a node of the temporal layer between two
/// block layers, so it is never in the layer of a walk. The idle patch still
/// holds its qubits. Thus each round of the longer node past the end of
/// the shorter one is compared with the last round of the shorter one. This
/// also counts the ancillas of that last round, so it errs on the side of
/// refusing. The round reported is the round of the longer node.
///
/// Why the index is sound although aligned lanes can start at different
/// moments (an `Anchor::End` lane is right aligned): emission never runs two
/// nodes that share a qubit at the same time. The unaligned Stim emitter
/// writes one node after another. The aligned emitter never puts two lanes
/// with a common qubit into one slot (`slices_conflict` in
/// `bloq_ir/src/alignment.rs`, test
/// `qubit_overlap_and_causal_reachability_serialize_lanes`). So a start
/// offset never turns an accepted pair into a real clash; the check is the
/// layout rule that a layer's nodes may run in parallel on hardware.
fn first_round_clash(
    bloq: &Bloq,
    tables: &mut RoundTables,
    (left_key, left): (UserKey, &UserPlacements),
    (right_key, right): (UserKey, &UserPlacements),
) -> Result<Option<(IVec2, u32)>, CompileError> {
    let collapsed = left.opaque || right.opaque;
    let left_rounds = user_round_qubits(bloq, tables, left_key, left, collapsed)?;
    let right_rounds = user_round_qubits(bloq, tables, right_key, right, collapsed)?;
    let mut best: Option<(i32, i32, u32)> = None;
    if left_rounds.is_empty() || right_rounds.is_empty() {
        return Ok(None);
    }
    for round in 0..left_rounds.len().max(right_rounds.len()) {
        let left = &left_rounds[round.min(left_rounds.len() - 1)];
        let right = &right_rounds[round.min(right_rounds.len() - 1)];
        let (mut i, mut j) = (0, 0);
        while i < left.len() && j < right.len() {
            let (a, b) = ((left[i].x, left[i].y), (right[j].x, right[j].y));
            match a.cmp(&b) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    let key = (a.0, a.1, round as u32);
                    if best.is_none_or(|previous| key < previous) {
                        best = Some(key);
                    }
                    break;
                }
            }
        }
    }
    Ok(best.map(|(x, y, round)| (IVec2::new(x, y), round)))
}

/// The source blocks of a node, for an error message.
fn block_names(node: &BloqNode) -> String {
    match &node.provenance {
        NodeProvenance::BlockComponent { members } if !members.is_empty() => {
            let names = members
                .iter()
                .map(|member| format!("({},{},{})", member.pos.x, member.pos.y, member.pos.z))
                .collect::<Vec<_>>();
            format!("[{}]", names.join(", "))
        }
        _ => "[no source block]".to_owned(),
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct QubitRun {
    pub(super) y: i32,
    pub(super) parity: i32,
    pub(super) start: i64,
    pub(super) end: i64,
}

impl QubitRun {
    pub(super) fn translated(
        self,
        offset: IVec2,
    ) -> Result<Self, bloq_circuit::CoordinateOverflowError> {
        let first = IVec2::new((2 * self.start + i64::from(self.parity)) as i32, self.y);
        let last = IVec2::new((2 * (self.end - 1) + i64::from(self.parity)) as i32, self.y);
        let first = bloq_circuit::checked_translate_coordinate(first, offset)?;
        let last = bloq_circuit::checked_translate_coordinate(last, offset)?;
        Ok(Self {
            y: first.y,
            parity: first.x.rem_euclid(2),
            start: i64::from(first.x.div_euclid(2)),
            end: i64::from(last.x.div_euclid(2)) + 1,
        })
    }
}

struct OccupiedRun {
    end: i64,
    users: Vec<(BloqNodeId, Option<ValueRef>)>,
}

fn merge_runs(mut runs: Vec<QubitRun>) -> Vec<QubitRun> {
    runs.sort_unstable_by_key(|run| (run.y, run.parity, run.start, run.end));
    let mut merged: Vec<QubitRun> = Vec::with_capacity(runs.len());
    for run in runs {
        if let Some(last) = merged.last_mut()
            && last.y == run.y
            && last.parity == run.parity
            && run.start <= last.end
        {
            last.end = last.end.max(run.end);
        } else {
            merged.push(run);
        }
    }
    merged
}

pub(super) fn template_qubit_runs(qubits: &[IVec2]) -> Vec<QubitRun> {
    merge_runs(
        qubits
            .iter()
            .map(|qubit| QubitRun {
                y: qubit.y,
                parity: qubit.x.rem_euclid(2),
                start: i64::from(qubit.x.div_euclid(2)),
                end: i64::from(qubit.x.div_euclid(2)) + 1,
            })
            .collect(),
    )
}

fn append_instance_runs(
    bloq: &Bloq,
    node: &BloqNode,
    instance: &TemplateInstance,
    template_runs: &mut crate::FxMap<TemplateId, Vec<QubitRun>>,
    runs: &mut Vec<QubitRun>,
) -> Result<(), CompileError> {
    let Some(template) = bloq.templates().get(instance.template_id) else {
        return Ok(());
    };
    let local = template_runs
        .entry(instance.template_id)
        .or_insert_with(|| template_qubit_runs(template.qubits()));
    for run in local {
        let run = match run.translated(instance.offset) {
            Ok(run) => run,
            Err(_) => {
                // Template qubits are stored in arbitrary order. Re-scan that
                // order to keep the old first-overflow diagnostic exactly.
                return Err(bloq
                    .node_qubits(node)
                    .expect_err("a run endpoint overflowed")
                    .into());
            }
        };
        runs.push(run);
    }
    Ok(())
}

fn append_node_runs(
    bloq: &Bloq,
    node: &BloqNode,
    template_runs: &mut crate::FxMap<TemplateId, Vec<QubitRun>>,
    runs: &mut Vec<QubitRun>,
    placements: &mut Vec<Placement>,
) -> Result<(), CompileError> {
    if let Some(region) = node.try_region() {
        for (_, body) in region.bodies() {
            for (_, body_node) in body.nodes() {
                append_node_runs(bloq, body_node, template_runs, runs, placements)?;
            }
        }
    } else if let Some(quantum) = node.try_quantum() {
        let mut seen = crate::FxSet::default();
        for instance in &quantum.instances {
            if seen.insert((instance.template_id, instance.offset)) {
                append_instance_runs(bloq, node, instance, template_runs, runs)?;
                placements.push((instance.template_id, instance.offset));
            }
        }
    }
    Ok(())
}

fn split_occupied_at(row: &mut BTreeMap<i64, OccupiedRun>, x: i64) {
    if let Some((&start, interval)) = row.range(..x).next_back()
        && x < interval.end
    {
        let end = interval.end;
        let users = interval.users.clone();
        row.get_mut(&start).expect("occupied interval exists").end = x;
        row.insert(x, OccupiedRun { end, users });
    }
}

fn insert_occupied(
    row: &mut BTreeMap<i64, OccupiedRun>,
    run: QubitRun,
    user: (BloqNodeId, Option<ValueRef>),
) {
    split_occupied_at(row, run.start);
    split_occupied_at(row, run.end);
    let mut gaps = Vec::new();
    let mut cursor = run.start;
    for (&start, interval) in row.range_mut(run.start..run.end) {
        if cursor < start {
            gaps.push((cursor, start));
        }
        interval.users.push(user);
        cursor = interval.end;
    }
    if cursor < run.end {
        gaps.push((cursor, run.end));
    }
    for (start, end) in gaps {
        row.insert(
            start,
            OccupiedRun {
                end,
                users: vec![user],
            },
        );
    }
}

fn guarded_footprints(
    bloq: &Bloq,
    level: &SubGraph,
    id: BloqNodeId,
    node: &BloqNode,
    template_runs: &mut crate::FxMap<TemplateId, Vec<QubitRun>>,
) -> Result<Vec<GuardedFootprint>, CompileError> {
    let Some(quantum) = node
        .try_quantum()
        .filter(|quantum| !quantum.guards.is_empty())
    else {
        let guard = node
            .activation
            .map(|slot| {
                level
                    .value_inputs(id)
                    .find(|input| input.slot == slot)
                    .map(|input| input.value_ref().expect("value input"))
                    .ok_or(BloqValidationError::MissingClassicalInput { node: id, slot })
            })
            .transpose()?;
        let mut runs = Vec::new();
        let mut placements = Vec::new();
        append_node_runs(bloq, node, template_runs, &mut runs, &mut placements)?;
        return Ok(vec![GuardedFootprint {
            guard,
            runs: merge_runs(runs),
            placements: Rc::new(placements),
            opaque: node.try_region().is_some(),
        }]);
    };
    // Keep the first producer for each slot, as the previous per-guard search did.
    let mut producers = crate::FxMap::default();
    for input in level.value_inputs(id) {
        producers
            .entry(input.slot)
            .or_insert(input.value_ref().expect("value input"));
    }
    let producer = |slot| {
        producers
            .get(&slot)
            .copied()
            .ok_or(BloqValidationError::MissingClassicalInput { node: id, slot })
    };
    let instance_ids = quantum
        .instances
        .iter()
        .map(|instance| instance.id)
        .collect::<crate::FxSet<_>>();
    let mut guards = crate::FxMap::default();
    for guard in &quantum.guards {
        let predicate = producer(guard.input)?;
        for &instance in &guard.instances {
            if !instance_ids.contains(&instance) || guards.insert(instance, predicate).is_some() {
                return Err(BloqValidationError::InvalidInstanceMergeStructure {
                    node: id,
                    source: NodeTemplateInstanceMergeError::InvalidMembership(format!(
                        "instance i{} is missing or registered more than once",
                        instance.0,
                    )),
                }
                .into());
            }
        }
    }
    let mut groups = crate::FxMap::<Option<ValueRef>, (Vec<QubitRun>, Vec<Placement>)>::default();
    let mut seen = crate::FxSet::default();
    for instance in &quantum.instances {
        let guard = guards.get(&instance.id).copied();
        let (runs, placements) = groups.entry(guard).or_default();
        if seen.insert((guard, instance.template_id, instance.offset)) {
            append_instance_runs(bloq, node, instance, template_runs, runs)?;
            placements.push((instance.template_id, instance.offset));
        }
    }
    Ok(groups
        .into_iter()
        .map(|(guard, (runs, placements))| GuardedFootprint {
            guard,
            runs: merge_runs(runs),
            placements: Rc::new(placements),
            opaque: false,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloq_circuit::GateType;
    use bloq_graph::{Block, BlockKind, WalkingBoundaryKind, WalkingKind};
    use bloq_ir::{
        BloqEdge, ClassicalExpr, RegionNode, SourceBlockRef,
        lowering::{BloqTemplate, TemplateInstanceId},
    };
    use glam::{IVec3, ivec2, ivec3};

    fn single_qubit_node(
        bloq: &mut Bloq,
        pos: glam::IVec3,
        gate: GateType,
        instance_id: TemplateInstanceId,
    ) -> BloqNode {
        let mut circuit = CoordCircuit::new();
        circuit.do_gate(gate, [ivec2(0, 0)]).unwrap();
        let template = bloq.add_template(BloqTemplate::new(circuit));
        let mut node = BloqNode::from_members(vec![SourceBlockRef { pos }]);
        node.expect_quantum_mut()
            .instances
            .push(TemplateInstance::new(instance_id, template, ivec2(0, 0)));
        node
    }

    fn same_layer_overlap_bloq(left: glam::IVec3, right: glam::IVec3) -> Bloq {
        let mut bloq = Bloq::new();
        let first = single_qubit_node(&mut bloq, left, GateType::H, TemplateInstanceId(0));
        bloq.add_node(first);
        let second = single_qubit_node(&mut bloq, right, GateType::X, TemplateInstanceId(1));
        bloq.add_node(second);
        bloq
    }

    #[test]
    fn interval_layout_matches_coordinate_oracle() {
        let cases = [
            vec![
                vec![(
                    vec![ivec2(-5, -1), ivec2(-3, -1), ivec2(-1, -1), ivec2(1, -1)],
                    IVec2::ZERO,
                )],
                vec![(vec![ivec2(-5, -1), ivec2(0, -1)], IVec2::X)],
            ],
            vec![
                vec![(vec![ivec2(-5, -2), ivec2(-3, -2), ivec2(-1, -2)], IVec2::X)],
                vec![(vec![ivec2(-5, -2), ivec2(-3, -2)], IVec2::ZERO)],
            ],
            vec![
                vec![
                    (vec![ivec2(0, 0), ivec2(2, 0), ivec2(4, 0)], IVec2::ZERO),
                    (vec![ivec2(0, 0), ivec2(2, 0)], ivec2(2, 0)),
                ],
                vec![(vec![ivec2(6, 0)], IVec2::ZERO)],
            ],
            vec![
                vec![(vec![ivec2(i32::MAX, 1)], IVec2::ZERO)],
                vec![(vec![ivec2(i32::MIN, 1)], IVec2::ZERO)],
                vec![(vec![ivec2(i32::MIN, 1), ivec2(i32::MAX, 1)], IVec2::ZERO)],
            ],
        ];
        for placements in cases {
            let mut bloq = Bloq::new();
            let mut coordinates = Vec::new();
            for (node_index, instances) in placements.into_iter().enumerate() {
                let mut node = BloqNode::from_members(vec![SourceBlockRef {
                    pos: ivec3(node_index as i32, 0, 0),
                }]);
                for (instance_index, (qubits, offset)) in instances.into_iter().enumerate() {
                    let mut circuit = CoordCircuit::new();
                    for qubit in qubits {
                        circuit.do_gate(GateType::H, [qubit]).unwrap();
                    }
                    let template = bloq.add_template(BloqTemplate::new(circuit));
                    node.expect_quantum_mut()
                        .instances
                        .push(TemplateInstance::new(
                            TemplateInstanceId(instance_index as u32),
                            template,
                            offset,
                        ));
                }
                coordinates.push(bloq.node_qubits(&node).unwrap());
                bloq.add_node(node);
            }
            let expected = (0..coordinates.len()).find_map(|right| {
                let mut conflict = None;
                for left in 0..right {
                    for qubit in coordinates[left].intersection(&coordinates[right]) {
                        let key = (left as u32, qubit.x, qubit.y);
                        if conflict.is_none_or(|previous| key < previous) {
                            conflict = Some(key);
                        }
                    }
                }
                conflict
                    .map(|(left, x, y)| (BloqNodeId(left), BloqNodeId(right as u32), ivec2(x, y)))
            });
            let actual = validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new());
            match (expected, actual) {
                (None, Ok(())) => {}
                (
                    Some((first, second, qubit)),
                    Err(CompileError::OverlappingNodeQubit {
                        first: actual_first,
                        second: actual_second,
                        qubit: actual_qubit,
                        round: 0,
                        ..
                    }),
                ) => assert_eq!(
                    (actual_first, actual_second, actual_qubit),
                    (first, second, qubit)
                ),
                (expected, actual) => panic!("coordinate oracle {expected:?}, layout {actual:?}"),
            }
        }
    }

    #[test]
    fn interval_layout_preserves_first_coordinate_overflow() {
        let mut bloq = Bloq::new();
        let mut circuit = CoordCircuit::new();
        circuit.do_gate(GateType::H, [ivec2(i32::MAX, 0)]).unwrap();
        circuit.do_gate(GateType::H, [ivec2(i32::MIN, 0)]).unwrap();
        let template = bloq.add_template(BloqTemplate::new(circuit));
        let mut node = BloqNode::from_members(vec![SourceBlockRef { pos: IVec3::ZERO }]);
        node.expect_quantum_mut()
            .instances
            .push(TemplateInstance::new(
                TemplateInstanceId(0),
                template,
                IVec2::X,
            ));
        let expected = bloq.node_qubits(&node).unwrap_err();
        bloq.add_node(node);
        assert!(matches!(
            validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new()),
            Err(CompileError::CoordinateOverflow(actual)) if actual == expected
        ));
    }

    #[test]
    fn interval_insert_matches_coordinate_users_after_overlaps() {
        let mut row = BTreeMap::new();
        let mut oracle = BTreeMap::<i64, Vec<_>>::new();
        for (id, start, end) in [(0, 0, 8), (1, 2, 6), (2, -2, 3), (3, 5, 10), (4, 0, 8)] {
            let user = (BloqNodeId(id), None);
            insert_occupied(
                &mut row,
                QubitRun {
                    y: 0,
                    parity: 0,
                    start,
                    end,
                },
                user,
            );
            for x in start..end {
                oracle.entry(x).or_default().push(user);
            }
        }
        for x in -3..11 {
            let actual = row
                .range(..=x)
                .next_back()
                .filter(|(_, interval)| x < interval.end)
                .map(|(_, interval)| interval.users.as_slice());
            assert_eq!(actual, oracle.get(&x).map(Vec::as_slice), "x={x}");
        }
    }

    #[test]
    fn guarded_overlap_inserts_both_users_for_later_node() {
        use bloq_ir::{ClassicalNode, QuantumGuard};

        fn row_node(bloq: &mut Bloq, xs: &[i32], id: u32) -> BloqNode {
            let mut circuit = CoordCircuit::new();
            for &x in xs {
                circuit.do_gate(GateType::H, [ivec2(x, 0)]).unwrap();
            }
            let template = bloq.add_template(BloqTemplate::new(circuit));
            let mut node = BloqNode::from_members(vec![SourceBlockRef {
                pos: ivec3(id as i32, 0, 0),
            }]);
            node.expect_quantum_mut()
                .instances
                .push(TemplateInstance::new(
                    TemplateInstanceId(id),
                    template,
                    IVec2::ZERO,
                ));
            node
        }

        let mut bloq = Bloq::new();
        let yes = bloq.add_node(BloqNode::classical(ClassicalNode::Compute {
            expr: ClassicalExpr::Const(true),
        }));
        let no = bloq.add_node(BloqNode::classical(ClassicalNode::Compute {
            expr: ClassicalExpr::Const(false),
        }));
        let mut first = row_node(&mut bloq, &[0, 2, 4, 6], 0);
        first.expect_quantum_mut().guards.push(QuantumGuard {
            input: 0,
            instances: vec![TemplateInstanceId(0)],
            ..Default::default()
        });
        let first = bloq.add_node(first);
        bloq.add_edge(yes, first, BloqEdge::value(0));
        let mut second = row_node(&mut bloq, &[2, 4, 6, 8], 1);
        second.expect_quantum_mut().guards.push(QuantumGuard {
            input: 0,
            instances: vec![TemplateInstanceId(1)],
            ..Default::default()
        });
        let second = bloq.add_node(second);
        bloq.add_edge(no, second, BloqEdge::value(0));
        let third_node = row_node(&mut bloq, &[6, 8], 2);
        let third = bloq.add_node(third_node);
        let error = validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new()).unwrap_err();
        assert!(matches!(
            error,
            CompileError::OverlappingNodeQubit {
                first: actual_first,
                second: actual_second,
                qubit,
                ..
            } if actual_first == first && actual_second == third && qubit == ivec2(6, 0)
        ));
    }

    #[test]
    fn guarded_layout_preserves_member_and_region_availability() {
        use bloq_ir::{ClassicalNode, QuantumGuard};

        let mut bloq = Bloq::new();
        let raw = bloq.add_node(BloqNode::classical(ClassicalNode::observable(0)));
        let guard = bloq.add_node(BloqNode::classical(ClassicalNode::Compute {
            expr: ClassicalExpr::In(0),
        }));
        bloq.add_edge(raw, guard, BloqEdge::value(0));
        let inverse = bloq.add_node(BloqNode::classical(ClassicalNode::Compute {
            expr: ClassicalExpr::Not(Box::new(ClassicalExpr::In(0))),
        }));
        bloq.add_edge(guard, inverse, BloqEdge::value(0));
        let mut left =
            single_qubit_node(&mut bloq, IVec3::ZERO, GateType::H, TemplateInstanceId(0));
        let extra = single_qubit_node(&mut bloq, IVec3::ZERO, GateType::X, TemplateInstanceId(1));
        left.expect_quantum_mut()
            .instances
            .extend(extra.expect_quantum().instances.iter().copied());
        left.expect_quantum_mut().instances[1].offset = IVec2::X;
        left.expect_quantum_mut().guards.push(QuantumGuard {
            input: 0,
            instances: vec![TemplateInstanceId(0)],
            ..Default::default()
        });
        let left = bloq.add_node(left);
        bloq.add_edge(guard, left, BloqEdge::value(0));
        let mut right =
            single_qubit_node(&mut bloq, IVec3::ZERO, GateType::H, TemplateInstanceId(2));
        right.expect_quantum_mut().guards.push(QuantumGuard {
            input: 0,
            instances: vec![TemplateInstanceId(2)],
            ..Default::default()
        });
        let right = bloq.add_node(right);
        bloq.add_edge(inverse, right, BloqEdge::value(0));

        validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new()).unwrap();
        let error = validate_bloq_qubit_layout_with_limits(
            &bloq,
            bloq_utils::boolean::BooleanLimits {
                max_steps: 0,
                ..bloq_utils::boolean::BooleanLimits::UNLIMITED
            },
        )
        .unwrap_err();
        assert!(matches!(&error, CompileError::BooleanResource(resource) if resource.limit == 0));
        assert!(error.resource_limit_help().is_some());
        bloq.node_mut(left).unwrap().expect_quantum_mut().instances[1].offset = IVec2::ZERO;
        assert!(matches!(
            validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new()),
            Err(CompileError::OverlappingNodeQubit { .. })
        ));

        bloq.node_mut(left).unwrap().expect_quantum_mut().instances[1].offset = IVec2::X;
        let mut child = bloq[right].clone();
        child.expect_quantum_mut().guards.clear();
        let mut body = SubGraph::new();
        body.add_node(child);
        let mut region = BloqNode::region(RegionNode::RepeatUntilSuccess {
            restart_condition: ClassicalExpr::Const(false),
            restart_source: None,
            body,
        });
        region.activation = Some(0);
        *bloq.node_mut(right).unwrap() = region;
        validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new()).unwrap();

        bloq.node_mut(inverse).unwrap().kind = bloq_ir::BloqNodeKind::Classical(
            ClassicalNode::Compute {
                expr: ClassicalExpr::Or(Box::new([
                    ClassicalExpr::In(0),
                    ClassicalExpr::Not(Box::new(ClassicalExpr::In(0))),
                ])),
            }
            .into(),
        );
        assert!(matches!(
            validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new()),
            Err(CompileError::OverlappingNodeQubit { .. })
        ));
    }

    #[test]
    fn guarded_layout_keeps_missing_input_before_membership_errors() {
        use bloq_ir::{ClassicalNode, QuantumGuard};

        let mut bloq = Bloq::new();
        let mut node =
            single_qubit_node(&mut bloq, IVec3::ZERO, GateType::H, TemplateInstanceId(0));
        node.expect_quantum_mut().guards.push(QuantumGuard {
            input: 7,
            instances: vec![TemplateInstanceId(99)],
            ..Default::default()
        });
        let id = bloq.add_node(node);
        assert!(matches!(
            guarded_footprints(&bloq, bloq.top(), id, &bloq[id], &mut crate::FxMap::default()),
            Err(CompileError::BloqValidation(
                BloqValidationError::MissingClassicalInput { node, slot: 7 }
            )) if node == id
        ));

        let predicate = bloq.add_node(BloqNode::classical(ClassicalNode::Compute {
            expr: ClassicalExpr::Const(true),
        }));
        bloq.add_edge(predicate, id, BloqEdge::value(7));
        assert!(matches!(
            guarded_footprints(&bloq, bloq.top(), id, &bloq[id], &mut crate::FxMap::default()),
            Err(CompileError::BloqValidation(
                BloqValidationError::InvalidInstanceMergeStructure {
                    node,
                    source: NodeTemplateInstanceMergeError::InvalidMembership(_)
                }
            )) if node == id
        ));

        bloq.node_mut(id).unwrap().expect_quantum_mut().guards[0].instances =
            vec![TemplateInstanceId(0), TemplateInstanceId(0)];
        assert!(matches!(
            guarded_footprints(&bloq, bloq.top(), id, &bloq[id], &mut crate::FxMap::default()),
            Err(CompileError::BloqValidation(
                BloqValidationError::InvalidInstanceMergeStructure {
                    node,
                    source: NodeTemplateInstanceMergeError::InvalidMembership(_)
                }
            )) if node == id
        ));

        bloq.node_mut(id).unwrap().expect_quantum_mut().guards[0].instances =
            vec![TemplateInstanceId(0)];
        let other = bloq.add_node(BloqNode::classical(ClassicalNode::Compute {
            expr: ClassicalExpr::Const(false),
        }));
        bloq.add_edge(other, id, BloqEdge::value(7));
        let first = bloq.value_inputs(id).find(|input| input.slot == 7).unwrap();
        let footprints = guarded_footprints(
            &bloq,
            bloq.top(),
            id,
            &bloq[id],
            &mut crate::FxMap::default(),
        )
        .unwrap();
        assert_eq!(footprints.len(), 1);
        assert_eq!(footprints[0].guard, first.value_ref());
    }

    /// A node whose circuit uses `first` in round 0 and, after a measurement
    /// and a tick, `second` in round 1.
    fn two_round_node(
        bloq: &mut Bloq,
        pos: glam::IVec3,
        first: glam::IVec2,
        second: glam::IVec2,
        instance_id: TemplateInstanceId,
    ) -> BloqNode {
        let mut circuit = CoordCircuit::new();
        circuit.do_gate(GateType::H, [first]).unwrap();
        circuit.measure(bloq_circuit::PauliBasis::Z, [first]);
        circuit.tick();
        circuit.do_gate(GateType::H, [second]).unwrap();
        let template = bloq.add_template(BloqTemplate::new(circuit));
        let mut node = BloqNode::from_members(vec![SourceBlockRef { pos }]);
        node.expect_quantum_mut()
            .instances
            .push(TemplateInstance::new(instance_id, template, ivec2(0, 0)));
        node
    }

    #[test]
    fn two_walks_on_one_qubit_in_one_round_are_refused_naming_both_blocks() {
        let walking = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::ONE).unwrap();
        let mut source = BlockGraph::new();
        source.add_block(Block::new(ivec3(0, 0, 0), BlockKind::Walking(walking)));
        source.add_block(Block::new(
            ivec3(0, 1, 0),
            BlockKind::Walking(walking.with_boundary(WalkingBoundaryKind::XZX)),
        ));
        let bloq = same_layer_overlap_bloq(ivec3(0, 0, 0), ivec3(0, 1, 0));

        let error = validate_bloq_qubit_layout_for_source(&bloq, &source)
            .expect_err("two walks on one qubit in one round clash");
        match &error {
            CompileError::OverlappingNodeQubit {
                first_blocks,
                second_blocks,
                qubit,
                round,
                ..
            } => {
                assert_eq!(first_blocks, "[(0,0,0)]");
                assert_eq!(second_blocks, "[(0,1,0)]");
                assert_eq!(*qubit, ivec2(0, 0));
                assert_eq!(*round, 0);
            }
            other => panic!("unexpected error {other:?}"),
        }
        let text = error.to_string();
        assert!(
            text.contains("(0,0,0)") && text.contains("(0,1,0)"),
            "{text}"
        );
        assert!(text.contains("round 0"), "{text}");
    }

    /// A slow slide `[UR,DR]` along `+x` and a wiggle in the cell above it,
    /// in one layer. A wiggle `[UR,DL]` steps up and down in the same rounds
    /// as the slide (in phase) and shares no qubit with it. A wiggle `[DL,UR]`
    /// steps down when the slide steps up (out of phase). Then both use the
    /// free line of qubits between the two patches in one round.
    #[test]
    fn a_wiggle_out_of_phase_with_a_slide_is_refused() {
        let graph = |wiggle: &str| {
            BlockGraph::from_blog_text(&format!(
                "BLOG 1.0

module main {{
in a: data = 0
in b: data = 1
out c: data = 4
out e: data = 5

0: Port [0, 0, 0] <In>
1: Port [0, 1, 0] <In>
2: walk ZXZ [0, 0, 1] -> [1, 0, 2] steps=[UR,DR]
3: walk ZXZ [0, 1, 1] -> [0, 1, 2] steps={wiggle}
4: Port [1, 0, 3] <Out>
5: Port [0, 1, 3] <Out>
[0, 0, 0] -> +Z
[0, 1, 0] -> +Z
[1, 0, 2] -> +Z
[0, 1, 2] -> +Z
}}
"
            ))
            .unwrap()
        };
        crate::compile(&graph("[UR,DL]"), 3).expect("the wiggle in phase shares no qubit");
        let error = crate::compile(&graph("[DL,UR]"), 3)
            .expect_err("the wiggle out of phase shares a qubit in one round");
        match &error {
            CompileError::OverlappingNodeQubit {
                first_blocks,
                second_blocks,
                qubit,
                ..
            } => {
                // The free line y = 2d + 1 = 7 between the two patches at d = 3.
                assert_eq!(qubit.y, 7, "{error}");
                let blocks = [first_blocks.as_str(), second_blocks.as_str()];
                assert!(blocks.contains(&"[(0,0,1)]"), "{error}");
                assert!(blocks.contains(&"[(0,1,1)]"), "{error}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    /// Two slides along `+x` in one layer. The first starts in the cell at
    /// `[0, 0]` and the second in the cell next to it, so they share the
    /// corridor between the cells. Each has its own step word.
    fn two_slides_in_one_corridor(first: &str, second: &str) -> BlockGraph {
        BlockGraph::from_blog_text(&format!(
            "BLOG 1.0

module main {{
in a: data = 0
in b: data = 1
out c: data = 4
out e: data = 5

0: Port [0, 0, 0] <In>
1: Port [1, 0, 0] <In>
2: walk ZXZ [0, 0, 1] -> [1, 0, 2] steps={first}
3: walk ZXZ [1, 0, 1] -> [2, 0, 2] steps={second}
4: Port [1, 0, 3] <Out>
5: Port [2, 0, 3] <Out>
[0, 0, 0] -> +Z
[1, 0, 0] -> +Z
[1, 0, 2] -> +Z
[2, 0, 2] -> +Z
}}
"
        ))
        .expect("the graph accepts two slides in one corridor, whatever their words")
    }

    /// Slides with different words that never use one qubit in one round are
    /// accepted. The pairs below are the ones measured: `[UR,DR]` with
    /// `[DR,UR]` at `d = 3` and `d = 5`, and at `d = 5` the default word with
    /// a word that has a head and a tail.
    #[test]
    fn slides_with_different_words_in_one_corridor_are_accepted_if_no_round_clashes() {
        for (distance, first, second) in [
            (3, "[UR,DR]", "[DR,UR]"),
            (3, "[DR,UR]", "[UR,DR]"),
            (5, "[UR,DR]", "[DR,UR]"),
            (5, "[UR,DR]", "UR,[UR,DR],DL"),
            (5, "[UR,DR]", "DR,[UR,DR],UL"),
        ] {
            crate::compile(&two_slides_in_one_corridor(first, second), distance)
                .unwrap_or_else(|error| panic!("d={distance} {first} | {second}: {error}"));
        }
    }

    /// A slide with the default word and a slide with a head `UL` and a tail
    /// `DR` first step back along `-x` while the other steps forward. In
    /// round 1 both then use one qubit. No pair of different words of
    /// diagonal half steps at `d = 3` is refused: a word has at most two extra
    /// rounds there, which leaves no room for a head and a tail that cancel.
    #[test]
    fn slides_with_different_words_that_clash_in_a_round_are_refused_naming_both_blocks() {
        let error = crate::compile(&two_slides_in_one_corridor("[UR,DR]", "UL,[UR,DR],DR"), 5)
            .expect_err("both slides use one qubit in round 1");
        match &error {
            CompileError::OverlappingNodeQubit {
                first_blocks,
                second_blocks,
                qubit,
                round,
                ..
            } => {
                let blocks = [first_blocks.as_str(), second_blocks.as_str()];
                assert!(blocks.contains(&"[(0,0,1)]"), "{error}");
                assert!(blocks.contains(&"[(1,0,1)]"), "{error}");
                assert_eq!(*qubit, ivec2(11, 3), "{error}");
                assert_eq!(*round, 1, "{error}");
            }
            other => panic!("unexpected error {other:?}"),
        }
        let text = error.to_string();
        assert!(text.contains("round 1"), "{text}");
        // At d = 3 the same head and tail exceed the extra rounds a word may take.
        let at_three = crate::compile(&two_slides_in_one_corridor("[UR,DR]", "UL,[UR,DR],DR"), 3)
            .expect_err("the word is too long at d = 3");
        assert!(
            matches!(at_three, CompileError::WalkingConstruction(_)),
            "{at_three}"
        );
        assert!(
            at_three
                .to_string()
                .contains("a word may take at most 2 extra rounds"),
            "{at_three}"
        );
    }

    /// Two slides in adjacent rows of one layer, with different round counts.
    /// The shorter one has 12 rounds. The longer one, with the tail `UR,DL`,
    /// uses in round 13 a qubit that the shorter one uses in its last round.
    /// Comparing only the rounds both nodes have accepted this pair.
    #[test]
    fn a_longer_node_is_checked_against_the_last_round_of_a_shorter_one() {
        let graph = BlockGraph::from_blog_text(
            "BLOG 1.0

module main {
in a: data = 0
in b: data = 1
out c: data = 4
out e: data = 5

0: Port [0, 0, 0] <In>
1: Port [0, 1, 0] <In>
2: walk ZXZ [0, 0, 1] -> [1, 0, 2] steps=[UR,DR],UR,DL
3: walk ZXZ [0, 1, 1] -> [1, 1, 2] steps=[DR,UR]
4: Port [1, 0, 3] <Out>
5: Port [1, 1, 3] <Out>
[0, 0, 0] -> +Z
[0, 1, 0] -> +Z
[1, 0, 2] -> +Z
[1, 1, 2] -> +Z
}
",
        )
        .expect("the graph accepts the two slides");
        let error = crate::compile(&graph, 5).expect_err("the longer slide meets the last round");
        match &error {
            CompileError::OverlappingNodeQubit {
                first_blocks,
                second_blocks,
                qubit,
                round,
                ..
            } => {
                let blocks = [first_blocks.as_str(), second_blocks.as_str()];
                assert!(blocks.contains(&"[(0,0,1)]"), "{error}");
                assert!(blocks.contains(&"[(0,1,1)]"), "{error}");
                assert_eq!(*qubit, ivec2(15, 11), "{error}");
                assert_eq!(*round, 13, "{error}");
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    /// Two slides of axial full steps in one corridor use the line of checks
    /// between the two patches in the same round, whether their words are
    /// equal or not. Each is its own node, so the round check refuses the
    /// pair and names both blocks. A slide of diagonal half steps to the left
    /// of an axial slide shares no qubit with it in any round.
    #[test]
    fn slides_of_axial_full_steps_in_one_corridor_are_refused_naming_both_blocks() {
        for (distance, first, second, qubit) in [
            (3, "[R]", "[R]", ivec2(8, 2)),
            (3, "R,[R]", "R,[R]", ivec2(8, 2)),
            (3, "[R]", "R,[R]", ivec2(8, 2)),
            (3, "[R]", "[UR,DR]", ivec2(8, 2)),
            (5, "[R]", "[R]", ivec2(12, 2)),
            (5, "R,R,[R]", "R,R,[R]", ivec2(12, 2)),
            (5, "[R,R]", "[UR,DR]", ivec2(12, 2)),
        ] {
            let error = crate::compile(&two_slides_in_one_corridor(first, second), distance)
                .expect_err(&format!("d={distance} {first} | {second} clash"));
            match &error {
                CompileError::OverlappingNodeQubit {
                    first_blocks,
                    second_blocks,
                    qubit: clash,
                    round,
                    ..
                } => {
                    let blocks = [first_blocks.as_str(), second_blocks.as_str()];
                    assert!(blocks.contains(&"[(0,0,1)]"), "{error}");
                    assert!(blocks.contains(&"[(1,0,1)]"), "{error}");
                    assert_eq!(*clash, qubit, "d={distance} {first} | {second}: {error}");
                    assert_eq!(*round, 0, "d={distance} {first} | {second}: {error}");
                }
                other => panic!("d={distance} {first} | {second}: unexpected error {other:?}"),
            }
        }
        for distance in [3, 5] {
            for second in ["[R]", "R,[R]"] {
                crate::compile(&two_slides_in_one_corridor("[UR,DR]", second), distance)
                    .unwrap_or_else(|error| panic!("d={distance} [UR,DR] | {second}: {error}"));
            }
        }
    }

    #[test]
    fn a_shared_qubit_in_different_rounds_is_accepted() {
        // The old whole footprint check refused this pair: both nodes touch
        // (0, 0) at one layer. Node 0 uses it in round 0 and node 1 in round 1.
        let mut bloq = Bloq::new();
        let first = two_round_node(
            &mut bloq,
            ivec3(0, 0, 0),
            ivec2(0, 0),
            ivec2(2, 0),
            TemplateInstanceId(0),
        );
        bloq.add_node(first);
        let second = two_round_node(
            &mut bloq,
            ivec3(1, 0, 0),
            ivec2(4, 0),
            ivec2(0, 0),
            TemplateInstanceId(1),
        );
        bloq.add_node(second);
        validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new())
            .expect("the shared qubit is used in different rounds");

        // The same pair with the second node's rounds swapped shares round 0.
        let mut bloq = Bloq::new();
        let first = two_round_node(
            &mut bloq,
            ivec3(0, 0, 0),
            ivec2(0, 0),
            ivec2(2, 0),
            TemplateInstanceId(0),
        );
        bloq.add_node(first);
        let second = two_round_node(
            &mut bloq,
            ivec3(1, 0, 0),
            ivec2(0, 0),
            ivec2(4, 0),
            TemplateInstanceId(1),
        );
        bloq.add_node(second);
        let error = validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new())
            .expect_err("the shared qubit is used in round 0 by both");
        assert!(matches!(
            error,
            CompileError::OverlappingNodeQubit { round: 0, .. }
        ));
    }

    #[test]
    fn source_aware_qubit_layout_rejects_unrelated_walking_overlap() {
        let walking = WalkingKind::new(WalkingBoundaryKind::ZXZ, IVec2::X).unwrap();
        let mut source = BlockGraph::new();
        source.add_block(Block::new(ivec3(0, 0, 0), BlockKind::Walking(walking)));
        source.add_block(Block::new(ivec3(3, 0, 0), BlockKind::Walking(walking)));

        let bloq = same_layer_overlap_bloq(ivec3(0, 0, 0), ivec3(3, 0, 0));

        let error = validate_bloq_qubit_layout_for_source(&bloq, &source)
            .expect_err("distant walking blocks do not justify overlapping qubits");

        assert!(
            error.to_string().contains("both use physical qubit"),
            "{error}"
        );
    }

    #[test]
    fn qubit_layout_check_descends_into_region_bodies() {
        // Two genuinely parallel (no connecting edge) same-layer nodes sharing a
        // physical qubit inside a retry body must be rejected — proof the check
        // reaches region-body nodes, which the old top-level-only scan missed.
        let mut bloq = Bloq::new();
        let mut body = SubGraph::new();
        let first = single_qubit_node(
            &mut bloq,
            ivec3(0, 0, 0),
            GateType::H,
            TemplateInstanceId(0),
        );
        body.add_node(first);
        let second = single_qubit_node(
            &mut bloq,
            ivec3(0, 0, 0),
            GateType::X,
            TemplateInstanceId(1),
        );
        body.add_node(second);
        bloq.add_node(BloqNode::region(RegionNode::RepeatUntilSuccess {
            restart_condition: ClassicalExpr::Const(false),
            restart_source: None,
            body,
        }));

        // Empty source: no walking soft-corridor exemption, so the identical
        // footprint at the same layer is a genuine overlap.
        let source = BlockGraph::new();
        let error = validate_bloq_qubit_layout_for_source(&bloq, &source)
            .expect_err("parallel overlapping nodes in a region body must be rejected");
        assert!(
            error.to_string().contains("both use physical qubit"),
            "{error}"
        );
    }

    #[test]
    fn qubit_layout_check_allows_sequential_region_body_overlap() {
        // Two same-layer nodes sharing a footprint but joined by a temporal edge
        // (the cultivation -> escape shape) are sequential, not concurrent, so
        // the shared qubit is legitimate and must NOT be flagged.
        let mut bloq = Bloq::new();
        let mut body = SubGraph::new();
        let first = single_qubit_node(
            &mut bloq,
            ivec3(0, 0, 0),
            GateType::H,
            TemplateInstanceId(0),
        );
        let first_id = body.add_node(first);
        let second = single_qubit_node(
            &mut bloq,
            ivec3(0, 0, 0),
            GateType::X,
            TemplateInstanceId(1),
        );
        let second_id = body.add_node(second);
        body.add_edge(first_id, second_id, BloqEdge::Order);
        bloq.add_node(BloqNode::region(RegionNode::RepeatUntilSuccess {
            restart_condition: ClassicalExpr::Const(false),
            restart_source: None,
            body,
        }));

        let source = BlockGraph::new();
        validate_bloq_qubit_layout_for_source(&bloq, &source)
            .expect("sequential same-layer footprint sharing in a body is valid");
    }

    #[test]
    fn region_footprint_does_not_get_vacuous_block_overlap_exemption() {
        let mut bloq = Bloq::new();
        let mut body = SubGraph::new();
        let body_node = single_qubit_node(
            &mut bloq,
            ivec3(0, 0, 0),
            GateType::H,
            TemplateInstanceId(0),
        );
        body.add_node(body_node);
        bloq.add_node(BloqNode::region(RegionNode::RepeatUntilSuccess {
            restart_condition: ClassicalExpr::Const(false),
            restart_source: None,
            body,
        }));
        let sibling = single_qubit_node(
            &mut bloq,
            ivec3(1, 0, 0),
            GateType::X,
            TemplateInstanceId(1),
        );
        bloq.add_node(sibling);

        let error = validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new())
            .expect_err("a region and sibling quantum node cannot overlap concurrently");
        assert!(error.to_string().contains("both use physical qubit"));
    }

    #[test]
    fn every_gallery_entry_passes_the_round_collision_check() {
        for item in bloq_graph::GalleryItem::iter() {
            let graph = item.build();
            let artifacts = crate::CompileContext::new(crate::CompileConfig::new(3))
                .compile(&graph)
                .unwrap_or_else(|error| panic!("{item:?} does not compile: {error}"));
            validate_bloq_qubit_layout_for_source(&artifacts.bloq, &graph)
                .unwrap_or_else(|error| panic!("{item:?}: {error}"));
        }
    }

    #[test]
    fn a_repeat_after_a_measurement_without_a_tick_stays_in_that_round() {
        // Node 0 measures (0, 0), then repeats a body on (6, 0) with no Tick,
        // so (6, 0) is used in round 0. Node 1 uses (6, 0) in round 0 too.
        let mut bloq = Bloq::new();
        let mut circuit = CoordCircuit::new();
        circuit.do_gate(GateType::H, [ivec2(0, 0)]).unwrap();
        circuit.measure(bloq_circuit::PauliBasis::Z, [ivec2(0, 0)]);
        let mut body = CoordCircuit::new();
        body.do_gate(GateType::X, [ivec2(6, 0)]).unwrap();
        let body_ops = body.body(body.entry_body()).unwrap().clone();
        let body_id = circuit.add_body(body_ops);
        circuit.push_repeat(body_id, 2);
        let template = bloq.add_template(BloqTemplate::new(circuit));
        let mut node = BloqNode::from_members(vec![SourceBlockRef {
            pos: ivec3(0, 0, 0),
        }]);
        node.expect_quantum_mut()
            .instances
            .push(TemplateInstance::new(
                TemplateInstanceId(0),
                template,
                ivec2(0, 0),
            ));
        bloq.add_node(node);
        let other = {
            let mut circuit = CoordCircuit::new();
            circuit.do_gate(GateType::Z, [ivec2(6, 0)]).unwrap();
            let template = bloq.add_template(BloqTemplate::new(circuit));
            let mut node = BloqNode::from_members(vec![SourceBlockRef {
                pos: ivec3(1, 0, 0),
            }]);
            node.expect_quantum_mut()
                .instances
                .push(TemplateInstance::new(
                    TemplateInstanceId(1),
                    template,
                    ivec2(0, 0),
                ));
            node
        };
        bloq.add_node(other);
        let error = validate_bloq_qubit_layout_for_source(&bloq, &BlockGraph::new())
            .expect_err("both use (6, 0) in round 0");
        assert!(matches!(
            error,
            CompileError::OverlappingNodeQubit { round: 0, qubit, .. } if qubit == ivec2(6, 0)
        ));
    }
}
