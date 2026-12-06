//! The round of an axial full step, one of the letters `U`, `D`, `L`, `R`.
//!
//! This module builds a letter, not a movement: a movement parallel to an
//! axis can also be made by a word of diagonal half steps, such as
//! `[UR,UL]` on `+y`, and those rounds are built in the parent module.
//!
//! An axial full step moves the patch by one line of data qubits (two units
//! of the physical qubit coordinates) in a single round. The round resets a new
//! line of data qubits ahead of the patch, runs CX moments that measure
//! every check of the old and of the new patch, and measures the trailing
//! line of data qubits. The check basis at a measure qubit is fixed in space,
//! so each check of one round has checks of the other basis in its place,
//! relative to the patch, in the next round.
//!
//! The round is written once, in a *step layout* with coordinates `x` and
//! `y`: the motion points to layout `+y`, as the letter `U` does, the leading
//! and trailing boundaries carry Z checks, and the two boundaries parallel to
//! the motion, named `L` and `R`, carry X checks. [`FullStepLayout`] maps the
//! layout onto the patch for each direction of motion and each boundary
//! orientation. When the leading boundary of the patch carries X checks, X
//! and Z are exchanged throughout.
//!
//! A four-qubit check is a bulk check and a two-qubit check is a boundary
//! check. The number of bulk checks and of boundary checks in each line grows
//! with the code distance `d`, while each bulk check keeps four data qubits
//! and each boundary check two. The CX moments of a check follow from where
//! the check sits: its line orthogonal to the motion, counted from the
//! trailing boundary, its line parallel to the motion, counted from the `L`
//! boundary, and its basis. On the lines of bulk checks next to the leading and trailing
//! boundaries the basis alternates from check to check, so each place there
//! holds an X check in one round and a Z check in the next, and the same
//! rule serves both rounds.

use bloq_circuit::{Chunk, CoordCircuit, GateType, PauliMap};
use bloq_graph::{Basis, StepLetter};
use glam::IVec2;

use super::{
    BasisCoordSets, CxLayer, Patch, Region, RegionKind, RegionQubits, RegionTrackingScratch,
    StepBuild, StepFrame, StepMode, Tile, data_coord_set, emit_measurements, emit_resets,
    flow_from_qubits, region_center, region_pauli_map, track_regions_through_cx, walking_error,
};
use crate::block::fixed_bulk::utils::{checkerboard_basis, reset_gate, tile_cx_schedule};
use crate::{CompileError, WalkError};

/// The CX moment of each corner of a check, in the order `UL`, `UR`, `DL`,
/// `DR` of the step layout. `None` marks a corner without a data qubit.
type CornerMoments = [Option<u8>; 4];

/// Layout offsets `(x, y)` of the corners, in [`CornerMoments`] order.
const CORNERS: [(i32, i32); 4] = [(0, 1), (1, 1), (0, 0), (1, 0)];

/// A boundary orthogonal to the motion, with its line of two-qubit Z checks
/// outside the lines of data qubits of the round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EndBoundary {
    /// Behind the trailing line of data qubits, which the round measures.
    Trailing,
    /// Ahead of the new line of data qubits, which the round resets.
    Leading,
}

/// A line of checks orthogonal to the motion, between two lines of data
/// qubits of the round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckLine {
    /// Between the trailing line of data qubits and the next one.
    Trailing,
    /// Between two lines of data qubits that stay in the patch.
    Kept,
    /// Between the old leading line of data qubits and the new one.
    Leading,
}

/// A boundary of the patch parallel to the motion, named by the letter that
/// points to it in the step layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParallelBoundary {
    Left,
    Right,
}

/// A line of bulk checks parallel to the motion, for distance five and above.
///
/// The lines are counted from the `L` boundary, starting at one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParallelLine {
    /// The first line.
    Left,
    /// The second line.
    SecondLeft,
    /// An odd line other than the first.
    Odd,
    /// An even line other than the second and the last.
    Even,
    /// The last line, which is even.
    Right,
}

impl ParallelLine {
    fn new(x: i32, distance: i32) -> Self {
        match x {
            1 => ParallelLine::Left,
            2 => ParallelLine::SecondLeft,
            c if c == distance - 1 => ParallelLine::Right,
            c if c % 2 == 1 => ParallelLine::Odd,
            _ => ParallelLine::Even,
        }
    }
}

/// Where a check sits in the step layout. `P` names a line of bulk checks
/// parallel to the motion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Position<P> {
    /// A two-qubit Z check of the leading or the trailing boundary.
    End(EndBoundary, P),
    /// A two-qubit X check of a boundary parallel to the motion.
    Parallel(CheckLine, ParallelBoundary),
    /// A four-qubit check.
    Bulk(CheckLine, Basis, P),
}

impl<P> Position<P> {
    /// Basis of the check in the step layout.
    fn basis(&self) -> Basis {
        match self {
            Position::End(..) => Basis::Z,
            Position::Parallel(..) => Basis::X,
            Position::Bulk(_, basis, _) => *basis,
        }
    }

    fn map_line<Q>(self, map: impl FnOnce(P) -> Q) -> Position<Q> {
        match self {
            Position::End(boundary, line) => Position::End(boundary, map(line)),
            Position::Parallel(checks, boundary) => Position::Parallel(checks, boundary),
            Position::Bulk(checks, basis, line) => Position::Bulk(checks, basis, map(line)),
        }
    }
}

const fn four(up_left: u8, up_right: u8, down_left: u8, down_right: u8) -> CornerMoments {
    [
        Some(up_left),
        Some(up_right),
        Some(down_left),
        Some(down_right),
    ]
}

const fn up(up_left: u8, up_right: u8) -> CornerMoments {
    [Some(up_left), Some(up_right), None, None]
}

const fn down(down_left: u8, down_right: u8) -> CornerMoments {
    [None, None, Some(down_left), Some(down_right)]
}

const fn right(up_right: u8, down_right: u8) -> CornerMoments {
    [None, Some(up_right), None, Some(down_right)]
}

const fn left(up_left: u8, down_left: u8) -> CornerMoments {
    [Some(up_left), None, Some(down_left), None]
}

/// Number of CX moments of the round for distance five and above. Distance
/// three has a round of one moment less, [`DISTANCE_THREE_MOMENTS`].
const SLIDING_MOMENTS: u8 = 6;

/// CX moments of one check in the six-moment round, for distance five and
/// above.
fn sliding_round_moments(position: Position<ParallelLine>) -> CornerMoments {
    match position {
        Position::End(EndBoundary::Trailing, line) => trailing_boundary_moments(line),
        Position::End(EndBoundary::Leading, line) => leading_boundary_moments(line),
        Position::Parallel(checks, boundary) => parallel_boundary_moments(checks, boundary),
        Position::Bulk(CheckLine::Trailing, basis, line) => trailing_line_moments(basis, line),
        Position::Bulk(CheckLine::Kept, basis, line) => kept_line_moments(basis, line),
        Position::Bulk(CheckLine::Leading, basis, line) => leading_line_moments(basis, line),
    }
}

/// The two-qubit X checks of the boundaries parallel to the motion.
const fn parallel_boundary_moments(checks: CheckLine, boundary: ParallelBoundary) -> CornerMoments {
    match (checks, boundary) {
        (CheckLine::Trailing, ParallelBoundary::Left) => right(5, 2),
        (CheckLine::Kept, ParallelBoundary::Left) => right(3, 1),
        (CheckLine::Trailing | CheckLine::Kept, ParallelBoundary::Right) => left(4, 0),
        (CheckLine::Leading, ParallelBoundary::Left) => right(1, 0),
        (CheckLine::Leading, ParallelBoundary::Right) => left(2, 0),
    }
}

/// The bulk checks whose data qubits all stay in the patch.
///
/// An X check traces an N over its data qubits (`DL`, `UL`, `DR`, `UR`) on
/// an odd line and a mirrored N (`DR`, `UR`, `DL`, `UL`) on an even line.
/// The order of a Z check also follows the parity of the line, and the
/// checks next to the `L` and `R` boundaries deviate.
const fn kept_line_moments(basis: Basis, line: ParallelLine) -> CornerMoments {
    match (basis, line) {
        // The X check next to the `L` boundary starts one moment late.
        (Basis::X, ParallelLine::Left) => four(2, 5, 1, 3),
        // X checks on odd lines trace an N.
        (Basis::X, ParallelLine::Odd) => four(2, 5, 0, 3),
        // X checks on even lines trace a mirrored N.
        (Basis::X, ParallelLine::SecondLeft | ParallelLine::Even) => four(5, 2, 3, 0),
        // The X check next to the `R` boundary starts one moment late.
        (Basis::X, ParallelLine::Right) => four(5, 2, 3, 1),
        // The Z checks of the two lines next to the `L` boundary.
        (Basis::Z, ParallelLine::Left) => four(2, 4, 0, 1),
        (Basis::Z, ParallelLine::SecondLeft) => four(4, 3, 0, 1),
        // Z checks on odd lines end on `UR`, then `UL`.
        (Basis::Z, ParallelLine::Odd) => four(5, 4, 1, 0),
        // Z checks on even lines end on `UL`, then `UR`.
        (Basis::Z, ParallelLine::Even | ParallelLine::Right) => four(4, 5, 2, 1),
    }
}

/// The boundary checks behind the trailing line of data qubits, two-qubit Z
/// checks. They lose their data qubits at the end of the round.
const fn trailing_boundary_moments(line: ParallelLine) -> CornerMoments {
    match line {
        // Odd lines hold these checks when the X checks of the trailing
        // line of bulk checks trace an N.
        ParallelLine::Left => up(2, 5),
        ParallelLine::Odd => up(0, 1),
        // Even lines hold them when those X checks trace a mirrored N.
        ParallelLine::SecondLeft => up(5, 2),
        ParallelLine::Even => up(4, 5),
        ParallelLine::Right => up(3, 1),
    }
}

/// The bulk checks between the trailing line of data qubits and the next
/// one. The X checks are measured for the last time; the Z checks become the
/// boundary checks of the new trailing boundary.
const fn trailing_line_moments(basis: Basis, line: ParallelLine) -> CornerMoments {
    match (basis, line) {
        // X checks on odd lines trace an N.
        (Basis::X, ParallelLine::Left) => four(2, 5, 1, 4),
        (Basis::X, ParallelLine::Odd) => four(3, 5, 1, 4),
        // The Z checks between them, on even lines.
        (Basis::Z, ParallelLine::SecondLeft) => four(4, 5, 1, 3),
        (Basis::Z, ParallelLine::Even) => four(4, 5, 0, 3),
        (Basis::Z, ParallelLine::Right) => four(4, 5, 3, 1),
        // X checks on even lines trace a mirrored N.
        (Basis::X, ParallelLine::SecondLeft) => four(5, 2, 4, 1),
        (Basis::X, ParallelLine::Even) => four(5, 2, 3, 1),
        (Basis::X, ParallelLine::Right) => four(5, 2, 4, 3),
        // The Z checks between them, on odd lines.
        (Basis::Z, ParallelLine::Left) => four(3, 4, 1, 2),
        (Basis::Z, ParallelLine::Odd) => four(5, 4, 3, 2),
    }
}

/// The bulk checks between the old leading line of data qubits and the new
/// one. The Z checks grow from boundary checks of two qubits to four; the X
/// checks are measured for the first time.
const fn leading_line_moments(basis: Basis, line: ParallelLine) -> CornerMoments {
    match (basis, line) {
        // New X checks on odd lines.
        (Basis::X, ParallelLine::Left | ParallelLine::Odd) => four(1, 5, 0, 2),
        // The growing Z checks between them, on even lines.
        (Basis::Z, ParallelLine::SecondLeft | ParallelLine::Even) => four(3, 5, 0, 1),
        (Basis::Z, ParallelLine::Right) => four(4, 5, 0, 1),
        // New X checks on even lines.
        (Basis::X, ParallelLine::SecondLeft) => four(5, 1, 2, 0),
        (Basis::X, ParallelLine::Even) => four(3, 1, 2, 0),
        (Basis::X, ParallelLine::Right) => four(4, 0, 2, 1),
        // The growing Z checks between them, on odd lines.
        (Basis::Z, ParallelLine::Left | ParallelLine::Odd) => four(4, 2, 1, 0),
    }
}

/// The boundary checks ahead of the new line of data qubits, two-qubit Z
/// checks measured for the first time.
const fn leading_boundary_moments(line: ParallelLine) -> CornerMoments {
    match line {
        // Odd lines hold these checks when the X checks of the trailing
        // line of bulk checks trace an N.
        ParallelLine::Left => down(0, 1),
        ParallelLine::Odd => down(0, 2),
        // Even lines hold them when those X checks trace a mirrored N.
        ParallelLine::SecondLeft => down(3, 0),
        ParallelLine::Even | ParallelLine::Right => down(5, 3),
    }
}

/// Number of CX moments of the round at distance three.
///
/// The round of five moments is used only at distance three, where its flow
/// checks and the distance tests pass. Whether a round of five moments
/// exists at distance five or more is not known.
///
/// Against the slow slide `[UR,UL]` that moves the patch by the same cell,
/// the walk `[U]` of one block uses 7 fewer qubits and 20 fewer moments at
/// distance three, 14 fewer qubits and 24 fewer moments at distance five, and
/// 21 fewer qubits and 32 fewer moments at distance seven. The test
/// `axial_full_steps_use_fewer_qubits_and_moments_than_the_slow_slide`
/// computes them from the compiled circuits.
const DISTANCE_THREE_MOMENTS: u8 = 5;

/// CX moments of one check in the round at distance three.
///
/// The two lines of bulk checks parallel to the motion are named by the
/// boundary they are next to. Distance three uses this round of five
/// moments; larger distances use the round of six moments.
const fn distance_three_round_moments(position: Position<ParallelBoundary>) -> CornerMoments {
    use CheckLine::{Kept, Leading, Trailing};
    use ParallelBoundary::{Left, Right};
    match position {
        // The boundary checks behind the trailing line of data qubits.
        Position::End(EndBoundary::Trailing, Left) => up(0, 2),
        Position::End(EndBoundary::Trailing, Right) => up(2, 0),
        // The checks between the trailing line of data qubits and the
        // middle one.
        Position::Parallel(Trailing, Left) => right(4, 3),
        Position::Bulk(Trailing, Basis::X, Left) => four(2, 3, 1, 4),
        Position::Bulk(Trailing, Basis::Z, Left) => four(1, 0, 2, 3),
        Position::Bulk(Trailing, Basis::X, Right) => four(3, 2, 4, 1),
        Position::Bulk(Trailing, Basis::Z, Right) => four(0, 1, 3, 2),
        Position::Parallel(Trailing, Right) => left(4, 3),
        // The checks between the middle line of data qubits and the leading
        // one.
        Position::Parallel(Kept, Left) => right(4, 1),
        Position::Bulk(Kept, Basis::X, Left) => four(4, 2, 3, 1),
        Position::Bulk(Kept, Basis::Z, Left) => four(3, 4, 0, 2),
        Position::Bulk(Kept, Basis::X, Right) => four(2, 4, 1, 3),
        Position::Bulk(Kept, Basis::Z, Right) => four(4, 3, 2, 0),
        Position::Parallel(Kept, Right) => left(4, 1),
        // The checks between the old leading line of data qubits and the
        // new one.
        Position::Parallel(Leading, Left) => right(4, 2),
        Position::Bulk(Leading, Basis::X, Left) => four(3, 1, 2, 0),
        Position::Bulk(Leading, Basis::Z, Left) => four(3, 2, 0, 1),
        Position::Bulk(Leading, Basis::X, Right) => four(1, 3, 0, 2),
        Position::Bulk(Leading, Basis::Z, Right) => four(4, 2, 1, 0),
        Position::Parallel(Leading, Right) => left(3, 2),
        // The boundary checks ahead of the new line of data qubits.
        Position::End(EndBoundary::Leading, Left) => down(4, 3),
        Position::End(EndBoundary::Leading, Right) => down(3, 4),
    }
}

/// The step layout of one round: layout coordinates of the old patch and
/// their placement in the physical qubit coordinates.
///
/// Data qubits have layout `x` and `y` in `1..=d`, with `y` counted from the
/// trailing boundary; the new line of data qubits has `y = d + 1`. A check
/// has `x` in `0..=d` and `y` in `0..=d + 1`, and touches the data qubits at
/// `x, x + 1` and `y, y + 1`.
#[derive(Debug, Clone, Copy)]
struct FullStepLayout {
    distance: i32,
    /// Centre of the old patch's data qubits.
    centre: IVec2,
    /// Unit vector of the motion, layout `+y`.
    unit_y: IVec2,
    /// Unit vector of layout `+x`, from the `L` boundary to the `R` boundary.
    unit_x: IVec2,
    /// Basis of the leading and trailing boundary checks of the patch. X and
    /// Z of the layout are exchanged when it is X.
    leading_basis: Basis,
}

/// One check of the round of an axial full step.
struct FullStepCheck {
    measure: IVec2,
    /// Basis in the patch (not in the layout).
    basis: Basis,
    /// Data qubit of each corner in [`CornerMoments`] order.
    corners: [Option<IVec2>; 4],
    moments: CornerMoments,
    /// Data qubits of the check in the old patch, if it has a tile there.
    old_data: Option<RegionQubits>,
    /// Data qubits of the check in the new patch, if it has a tile there.
    new_data: Option<RegionQubits>,
    /// Data qubits of the check on the new line of data qubits, which the
    /// round resets.
    fresh_data: RegionQubits,
}

impl FullStepLayout {
    fn new(old_patch: &Patch, step: IVec2, top_basis: Basis, distance: u32) -> Self {
        // `CompileConfig::try_new` admits only odd distances of at least 3.
        // Only then does the check basis pattern, which is fixed in space,
        // repeat at the next cell.
        debug_assert!(
            distance >= 3 && !distance.is_multiple_of(2),
            "the code distance is odd and at least 3"
        );
        let unit_y = step / 2;
        debug_assert_eq!(
            unit_y.abs().element_sum(),
            1,
            "an axial full step is parallel to one axis"
        );
        let mut min = IVec2::MAX;
        let mut max = IVec2::MIN;
        for q in old_patch
            .tiles()
            .iter()
            .flat_map(|tile| tile.data_slots().iter().flatten())
        {
            min = min.min(*q);
            max = max.max(*q);
        }
        // Layout `+x` is to the right of the motion when the top boundary
        // carries Z checks, and to its left otherwise. This keeps the check
        // basis pattern of the layout fixed for every direction.
        let right = IVec2::new(unit_y.y, -unit_y.x);
        let unit_x = match top_basis {
            Basis::Z => right,
            Basis::X => -right,
        };
        let leading_basis = if unit_y.x == 0 {
            top_basis
        } else {
            top_basis.flip()
        };
        Self {
            distance: distance as i32,
            centre: (min + max) / 2,
            unit_y,
            unit_x,
            leading_basis,
        }
    }

    fn data(&self, x: i32, y: i32) -> IVec2 {
        let d = self.distance;
        self.centre + self.unit_x * (2 * x - 1 - d) + self.unit_y * (2 * y - 1 - d)
    }

    fn check(&self, x: i32, y: i32) -> IVec2 {
        let d = self.distance;
        self.centre + self.unit_x * (2 * x - d) + self.unit_y * (2 * y - d)
    }

    /// Exchange X and Z between the patch and the layout when the leading
    /// boundary of the patch carries X checks. The map is its own inverse.
    fn to_layout_basis(self, basis: Basis) -> Basis {
        match self.leading_basis {
            Basis::Z => basis,
            Basis::X => basis.flip(),
        }
    }

    /// Where the check at layout `(x, y)` sits, or `None` where the lattice
    /// holds no check of either patch: beyond the leading or the trailing
    /// boundary an X site or a site on a boundary parallel to the motion,
    /// and on a boundary parallel to the motion a Z site.
    fn position(&self, x: i32, y: i32) -> Option<Position<i32>> {
        enum Orthogonal {
            Boundary(EndBoundary),
            Line(CheckLine),
        }
        let d = self.distance;
        let orthogonal = match y {
            0 => Orthogonal::Boundary(EndBoundary::Trailing),
            1 => Orthogonal::Line(CheckLine::Trailing),
            y if y == d => Orthogonal::Line(CheckLine::Leading),
            y if y == d + 1 => Orthogonal::Boundary(EndBoundary::Leading),
            _ => Orthogonal::Line(CheckLine::Kept),
        };
        let parallel = match x {
            0 => Some(ParallelBoundary::Left),
            x if x == d => Some(ParallelBoundary::Right),
            _ => None,
        };
        // The check basis is fixed in space.
        let basis = self.to_layout_basis(checkerboard_basis(self.check(x, y)));
        match (orthogonal, parallel, basis) {
            (Orthogonal::Boundary(boundary), None, Basis::Z) => Some(Position::End(boundary, x)),
            (Orthogonal::Line(checks), Some(boundary), Basis::X) => {
                Some(Position::Parallel(checks, boundary))
            }
            (Orthogonal::Line(checks), None, basis) => Some(Position::Bulk(checks, basis, x)),
            (Orthogonal::Boundary(_), None, Basis::X)
            | (Orthogonal::Boundary(_), Some(_), _)
            | (Orthogonal::Line(_), Some(_), Basis::Z) => None,
        }
    }

    fn moments(&self, position: Position<i32>) -> CornerMoments {
        let d = self.distance;
        if d == 3 {
            distance_three_round_moments(position.map_line(|x| match x {
                1 => ParallelBoundary::Left,
                _ => ParallelBoundary::Right,
            }))
        } else {
            sliding_round_moments(position.map_line(|x| ParallelLine::new(x, d)))
        }
    }

    /// Five moments at distance three and six above. The saved moment appears
    /// to be possible only at distance three, see [`DISTANCE_THREE_MOMENTS`].
    fn moment_count(&self) -> u8 {
        if self.distance == 3 {
            DISTANCE_THREE_MOMENTS
        } else {
            SLIDING_MOMENTS
        }
    }

    /// Every check of the round: the tiles of the old patch and of the new
    /// one, ordered by layout `y`, then `x`.
    fn checks(&self) -> Vec<FullStepCheck> {
        let d = self.distance;
        let mut checks = Vec::with_capacity(((d + 1) * (d + 1)) as usize);
        for y in 0..=d + 1 {
            for x in 0..=d {
                let Some(position) = self.position(x, y) else {
                    continue;
                };
                let moments = self.moments(position);
                let corners: [Option<IVec2>; 4] = std::array::from_fn(|index| {
                    let (dx, dy) = CORNERS[index];
                    moments[index].map(|_| self.data(x + dx, y + dy))
                });
                // The old patch holds the data qubits at y in 1..=d and the
                // new patch those at y in 2..=d + 1.
                let mut old_data = RegionQubits::new();
                let mut new_data = RegionQubits::new();
                let mut fresh_data = RegionQubits::new();
                for ((_, dy), corner) in CORNERS.iter().zip(corners) {
                    let Some(qubit) = corner else { continue };
                    let data_y = y + dy;
                    if data_y <= d {
                        old_data.push(qubit);
                    }
                    if data_y >= 2 {
                        new_data.push(qubit);
                    }
                    if data_y == d + 1 {
                        fresh_data.push(qubit);
                    }
                }
                let corner_count = corners.iter().flatten().count();
                // An X check is a tile of a patch that holds all of its data
                // qubits. A Z check is also one with the half that the patch
                // holds, as a boundary check of the leading or trailing boundary.
                let tile = |mut data: RegionQubits| {
                    let kept = match position.basis() {
                        Basis::X => data.len() == corner_count,
                        Basis::Z => !data.is_empty(),
                    };
                    kept.then(|| {
                        data.sort_unstable_by_key(|q| (q.y, q.x));
                        data
                    })
                };
                let (old_data, new_data) = (tile(old_data), tile(new_data));
                debug_assert!(old_data.is_some() || new_data.is_some());
                checks.push(FullStepCheck {
                    measure: self.check(x, y),
                    basis: self.to_layout_basis(position.basis()),
                    corners,
                    moments,
                    old_data,
                    new_data,
                    fresh_data,
                });
            }
        }
        checks
    }
}

/// The patch made of the checks that `data` gives data qubits. The slots of a
/// tile follow the standard patch with top boundary basis `top_basis`.
fn patch_of<'a>(
    checks: &'a [FullStepCheck],
    top_basis: Basis,
    data: impl Fn(&'a FullStepCheck) -> Option<&'a RegionQubits>,
) -> Patch {
    let mut tiles: Vec<Tile> = checks
        .iter()
        .filter_map(|check| {
            let data = data(check)?;
            let order = tile_cx_schedule(check.basis, top_basis).compact();
            Some(Tile::new(
                check.basis,
                check.measure,
                order.map(|corner| {
                    let qubit = check.measure + corner.to_ivec2();
                    data.contains(&qubit).then_some(qubit)
                }),
            ))
        })
        .collect();
    tiles.sort();
    Patch::from_sorted_tiles(tiles)
}

/// The stabilizer a check has on entering the round, with the qubits it
/// covers: its tile in the old patch, together with the freshly reset data
/// qubits of the new line when the reset is in the check's basis. The boundary
/// checks ahead of the patch enter on reset qubits alone.
fn entering_stabilizer(
    check: &FullStepCheck,
    leading_basis: Basis,
    mode: StepMode,
) -> Option<(RegionQubits, PauliMap)> {
    let mut qubits = RegionQubits::new();
    if check.basis == leading_basis {
        qubits.extend(check.fresh_data.iter().copied());
    }
    let Some(data) = &check.old_data else {
        return (!qubits.is_empty()).then(|| (qubits, PauliMap::empty()));
    };
    let input = match mode {
        // The data qubits were just reset in `basis`: checks of that basis
        // start in a known state, the others in a random one.
        StepMode::Init { basis } if basis != check.basis => return None,
        StepMode::Init { .. } => PauliMap::empty(),
        StepMode::Bulk | StepMode::Meas { .. } => {
            region_pauli_map(data.iter().copied(), check.basis)
        }
    };
    qubits.extend(data.iter().copied());
    Some((qubits, input))
}

/// Build the chunk of one axial full step from `old_patch`.
///
/// Flows come from tracking stabilizers through the CX moments. Every check
/// with a stabilizer on entering the round gets a flow from that stabilizer to
/// its measurement. Every check also gets the flow its measure qubit's reset
/// creates: it ends on the check's tile in the new patch, or only in
/// measurements when the trailing line of data qubits takes the check's last
/// data qubits
/// with it.
pub(super) fn make_full_step_chunk(
    old_patch: &Patch,
    step: StepLetter,
    top_basis: Basis,
    distance: u32,
    mode: StepMode,
) -> Result<StepBuild, CompileError> {
    let layout = FullStepLayout::new(old_patch, step.vector(), top_basis, distance);
    let checks = layout.checks();
    debug_assert_eq!(
        *old_patch,
        patch_of(&checks, top_basis, |check| check.old_data.as_ref()),
        "the patch entering an axial full step is the one its layout expects"
    );
    let d = layout.distance;
    let leading_basis = layout.leading_basis;
    let frame = StepFrame::covering(old_patch);

    let mut circuit = CoordCircuit::new();
    if let StepMode::Init { basis } = mode {
        circuit.do_gate(
            reset_gate(basis),
            data_coord_set(old_patch, frame).sorted_coords(),
        )?;
    }
    let mut resets = BasisCoordSets::new(frame);
    for check in &checks {
        resets.get_mut(check.basis).insert(check.measure);
    }
    for x in 1..=d {
        resets.get_mut(leading_basis).insert(layout.data(x, d + 1));
    }
    emit_resets(&mut circuit, &resets)?;
    circuit.tick();

    // Region `i` belongs to check `owners[i]`.
    let mut regions = Vec::with_capacity(2 * checks.len());
    let mut owners = Vec::with_capacity(2 * checks.len());
    for (index, check) in checks.iter().enumerate() {
        let mut created = RegionQubits::new();
        created.push(check.measure);
        regions.push(Region {
            qubits: created,
            basis: check.basis,
            kind: RegionKind::Expanding,
            reinclude: None,
            input: PauliMap::empty(),
        });
        owners.push(index);
        if let Some((mut qubits, input)) = entering_stabilizer(check, leading_basis, mode) {
            qubits.push(check.measure);
            regions.push(Region {
                qubits,
                basis: check.basis,
                kind: RegionKind::Contracting,
                reinclude: None,
                input,
            });
            owners.push(index);
        }
    }

    let mut layer = CxLayer::new(frame);
    let mut scratch = RegionTrackingScratch::new(frame);
    for index in 0..layout.moment_count() {
        layer.reset(frame);
        for check in &checks {
            for (corner, slot) in check.corners.iter().zip(check.moments) {
                let (Some(data), Some(slot)) = (*corner, slot) else {
                    continue;
                };
                if slot != index {
                    continue;
                }
                debug_assert!(
                    layer.is_idle(check.measure) && layer.is_idle(data),
                    "a qubit takes part in one CX gate per moment"
                );
                // An X check controls its data qubits; a Z check is their target.
                let (control, target) = match check.basis {
                    Basis::X => (check.measure, data),
                    Basis::Z => (data, check.measure),
                };
                // `CxLayer` names the gate's target first (see `make_cx_layer`).
                layer.add_pair(target, control);
            }
        }
        layer.collect_pairs();
        track_regions_through_cx(&mut regions, &layer, &mut scratch);
        circuit.do_gate(GateType::CX, layer.stim_targets())?;
        circuit.tick();
    }

    let patch = patch_of(&checks, top_basis, |check| check.new_data.as_ref());
    let mut measurements = BasisCoordSets::new(frame);
    for check in &checks {
        measurements.get_mut(check.basis).insert(check.measure);
    }
    for x in 1..=d {
        measurements
            .get_mut(leading_basis)
            .insert(layout.data(x, 1));
    }
    if let StepMode::Meas { basis } = mode {
        measurements
            .get_mut(basis)
            .union_with(&data_coord_set(&patch, frame));
    }
    let measurement_ids = emit_measurements(&mut circuit, &measurements);
    circuit.tick();

    let mut flows = Vec::with_capacity(regions.len());
    for (region, &owner) in regions.iter().zip(&owners) {
        let check = &checks[owner];
        let basis = region.basis;
        let measured = |q: IVec2| measurements.get(basis).contains(q);
        let center = region_center(&region.qubits);
        match region.kind {
            RegionKind::Contracting => {
                if let Some(&qubit) = region.qubits.iter().find(|&&q| !measured(q)) {
                    return Err(walking_error(WalkError::ContractingKeptUnmeasuredQubit {
                        basis,
                        qubit,
                    }));
                }
                flows.push(flow_from_qubits(
                    region.input.clone(),
                    PauliMap::empty(),
                    region.qubits.iter().copied(),
                    region.qubits.len(),
                    center,
                    &measurement_ids,
                )?);
            }
            RegionKind::Expanding => {
                let output: &[IVec2] = check.new_data.as_deref().unwrap_or(&[]);
                let covers_output = output.iter().all(|q| region.qubits.contains(q));
                let rest_measured = region
                    .qubits
                    .iter()
                    .all(|&q| output.contains(&q) || measured(q));
                if !(covers_output && rest_measured) {
                    // An X check of the layout that leaves the patch with the
                    // trailing line of data qubits creates nothing.
                    debug_assert!(
                        check.new_data.is_none(),
                        "a check of the new patch ends on its stabilizer"
                    );
                    continue;
                }
                let closes = match mode {
                    StepMode::Meas { basis: final_basis } if final_basis == basis => true,
                    // The final data measurements destroy the other basis.
                    StepMode::Meas { .. } if !output.is_empty() => continue,
                    StepMode::Meas { .. } | StepMode::Bulk | StepMode::Init { .. } => false,
                };
                let (end, measured_qubits): (PauliMap, RegionQubits) = if closes {
                    (PauliMap::empty(), region.qubits.clone())
                } else {
                    (
                        region_pauli_map(output.iter().copied(), basis),
                        region
                            .qubits
                            .iter()
                            .copied()
                            .filter(|q| !output.contains(q))
                            .collect(),
                    )
                };
                flows.push(flow_from_qubits(
                    PauliMap::empty(),
                    end,
                    measured_qubits,
                    region.qubits.len(),
                    center,
                    &measurement_ids,
                )?);
            }
        }
    }

    Ok(StepBuild {
        chunk: Chunk { circuit, flows },
        patch,
        regions: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use bloq_stim::StimFlowVerifier;
    use rstest::rstest;

    use super::super::translate_patch;
    use super::*;
    use crate::block::fixed_bulk::utils::make_normal_surface_code_patch;

    #[rstest]
    fn every_axial_full_step_has_its_flows_and_the_word_ends_on_the_next_cell(
        #[values(3, 5, 7, 9)] distance: u32,
        #[values(Basis::X, Basis::Z)] top_basis: Basis,
        #[values(StepLetter::Up, StepLetter::Down, StepLetter::Left, StepLetter::Right)]
        step: StepLetter,
    ) {
        let start = make_normal_surface_code_patch(distance, top_basis);
        let mut patch = start.clone();
        let d = distance as usize;
        for _ in 0..=distance {
            let build = make_full_step_chunk(&patch, step, top_basis, distance, StepMode::Bulk)
                .expect("axial full step");
            build.chunk.verify_flows(None, None).expect("valid flows");
            // One flow into and one out of each of the d^2 - 1 checks of a
            // patch, and one closed flow for each of the d - 1 two-qubit
            // boundary checks that enter or leave at the leading and trailing
            // boundaries.
            assert_eq!(build.chunk.flows.len(), 2 * (d * d - 1) + (d - 1));
            assert!(build.regions.is_empty());
            patch = build.patch;
        }
        let moved = translate_patch(&start, step.vector() * (distance as i32 + 1));
        assert_eq!(patch, moved);
    }

    #[rstest]
    fn axial_full_steps_open_and_close_in_either_basis(
        #[values(3, 5)] distance: u32,
        #[values(Basis::X, Basis::Z)] top_basis: Basis,
        #[values(StepLetter::Up, StepLetter::Left)] step: StepLetter,
        #[values(Basis::X, Basis::Z)] basis: Basis,
    ) {
        let patch = make_normal_surface_code_patch(distance, top_basis);
        let checks = (distance * distance - 1) as usize;
        let boundary = (distance - 1) as usize / 2;
        for mode in [StepMode::Init { basis }, StepMode::Meas { basis }] {
            let build = make_full_step_chunk(&patch, step, top_basis, distance, mode)
                .expect("axial full step");
            build.chunk.verify_flows(None, None).expect("valid flows");
            // Only the checks of the reset or measured basis keep their flow
            // at that end; the closed flows of the two boundaries stay.
            assert_eq!(build.chunk.flows.len(), checks + checks / 2 + 2 * boundary);
        }
    }

    /// A step orthogonal to the motion leaves its line and a step back returns
    /// to it: the patch that enters every step is the one its layout expects
    /// (a debug assertion of the step), and the word ends on the next cell.
    #[rstest]
    fn axial_full_steps_orthogonal_to_the_motion_keep_the_patch_and_return(
        #[values(3, 5)] distance: u32,
        #[values(Basis::X, Basis::Z)] top_basis: Basis,
        #[values(
            (StepLetter::Up, StepLetter::Right),
            (StepLetter::Up, StepLetter::Left),
            (StepLetter::Left, StepLetter::Up),
            (StepLetter::Right, StepLetter::Down)
        )]
        steps: (StepLetter, StepLetter),
    ) {
        let (forward, turned) = steps;
        let back = StepLetter::ALL
            .into_iter()
            .find(|step| step.vector() == -turned.vector())
            .expect("every step has an opposite");
        let start = make_normal_surface_code_patch(distance, top_basis);
        let d = distance as usize;
        let walk = |word: &[StepLetter]| {
            word.iter().fold(start.clone(), |patch, &step| {
                let build = make_full_step_chunk(&patch, step, top_basis, distance, StepMode::Bulk)
                    .expect("axial full step");
                build.chunk.verify_flows(None, None).expect("valid flows");
                assert_eq!(build.chunk.flows.len(), 2 * (d * d - 1) + (d - 1));
                build.patch
            })
        };
        assert_eq!(walk(&[turned, back]), start);
        assert_eq!(walk(&[turned, forward, back, forward]), walk(&[forward; 2]));
        let mut word = vec![turned];
        word.extend(vec![forward; d + 1]);
        word.push(back);
        let moved = translate_patch(&start, forward.vector() * (distance as i32 + 1));
        assert_eq!(walk(&word), moved);
    }
}
