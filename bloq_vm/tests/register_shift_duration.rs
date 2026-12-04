//! The duration of the lowered register shift against its aligned Stim circuit.

use bloq_compile::{CompileConfig, CompileContext};
use bloq_stim::{BloqStimOptions, emit_bloq_stim_with};
use bloq_vm::{LoweringConfig, lower};

/// The longest chain of task durations, in moments, follows the moments of the
/// aligned Stim circuit. The lines of the register shift run in step in both.
#[test]
fn the_longest_chain_of_task_durations_matches_the_stim_moments() {
    let blog = include_str!("../../docs/examples/viewers/register-shift.blog");
    let graph = bloq_graph::parse_blog_to_graph(blog).expect("the register shift parses");
    for distance in [3_u32, 5] {
        let bloq = CompileContext::new(CompileConfig::new(distance))
            .compile(&graph)
            .expect("the register shift compiles")
            .bloq;
        let text = emit_bloq_stim_with(&bloq, &BloqStimOptions::new().with_align_moments(true))
            .expect("the program emits Stim");
        let moments = text.lines().filter(|line| *line == "TICK").count();

        let program = lower(&bloq, &LoweringConfig::default()).expect("the program lowers");
        let mut finish = vec![0.0_f64; program.tasks.len()];
        for (index, task) in program.tasks.iter().enumerate() {
            let start = task
                .dependencies
                .iter()
                .map(|&dependency| finish[dependency as usize])
                .fold(task.release, f64::max);
            finish[index] = start + task.duration;
        }
        let longest = finish.iter().copied().fold(0.0, f64::max);
        // The aligned emitter ends every slot with a TICK. In a slot where nodes
        // end, it emits the detectors of the nodes whose circuit ends with a
        // Tick, and can then add one more TICK (`needs_boundary_tick` in
        // `bloq_stim/src/bloq.rs`). No task counts that TICK. The register
        // shift gets two of them, at distance 3 and at distance 5.
        assert_eq!(longest + 2.0, moments as f64, "d{distance}");
    }
}
