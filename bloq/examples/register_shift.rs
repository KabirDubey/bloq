// [build-start]
use bloq::graph::{
    InstancePort, ModuleInstance, ModuleInterface, ModuleRotation, PortDirection,
    QuantumConnection, QuantumPort, WalkingBoundaryKind, WalkingKind,
};
use bloq::prelude::*;
use glam::IVec2;

/// Patches in one line, and lines in the register.
const PATCHES: i32 = 2;

/// A walking block on `ZXZ` boundaries that moves by `movement` cells.
fn walk(start: IVec3, movement: IVec2) -> Result<Block> {
    let kind = WalkingKind::new(WalkingBoundaryKind::ZXZ, movement)?;
    Ok(Block::new(start, BlockKind::Walking(kind)))
}

fn port(position: IVec3, role: PortRole) -> Result<Block> {
    Ok(Block::new(position, BlockKind::Port).with_port_role(role)?)
}

fn quantum_port(name: String, position: IVec3, direction: PortDirection) -> QuantumPort {
    QuantumPort {
        name,
        position,
        direction,
        resource_type: "data".into(),
    }
}

/// One line of patches. Each patch walks `stages` times, and each walk uses the
/// step word that its movement gives by default.
fn line(name: &str, movement: IVec2, stages: i32) -> Result<BlockGraph> {
    let mut body = BlockGraph::new();
    let mut ports = Vec::new();
    let top = 2 * stages + 1;
    for x in 0..PATCHES {
        let end_x = x + movement.x;
        body.try_add_block(port(IVec3::new(x, 0, 0), PortRole::Input)?)?;
        for stage in 0..stages {
            let z = 1 + 2 * stage;
            body.try_add_block(walk(IVec3::new(x, 0, z), movement)?)?;
        }
        body.try_add_block(port(IVec3::new(end_x, 0, top), PortRole::Output)?)?;
        body.try_add_pipe(Pipe::new([x, 0, 0], Direction::ZPLUS))?;
        for stage in 0..stages {
            body.try_add_pipe(Pipe::new([end_x, 0, 2 + 2 * stage], Direction::ZPLUS))?;
        }
        ports.push(quantum_port(
            format!("q{x}_in"),
            IVec3::new(x, 0, 0),
            PortDirection::Input,
        ));
        ports.push(quantum_port(
            format!("q{x}_out"),
            IVec3::new(end_x, 0, top),
            PortDirection::Output,
        ));
    }
    let interface = ModuleInterface {
        quantum_ports: ports,
        ..Default::default()
    };
    Ok(BlockGraph::definition(
        name,
        body,
        interface,
        vec![],
        vec![],
        vec![],
    ))
}

fn build_graph() -> Result<BlockGraph> {
    // Two stacked in place walks of d + 1 rounds make 2d + 2 rounds, as long
    // as one slow slide of a whole cell.
    let wiggle = line("WiggleLine", IVec2::ZERO, 2)?;
    let slide = line("SlideLine", IVec2::new(1, 0), 1)?;
    let top = [5, 3]; // z of the output Ports of the wiggle and the slide

    let mut main = BlockGraph::new();
    let mut instances = Vec::new();
    let mut connections = Vec::new();
    let mut place =
        |instance: &str, definition: &str, y: i32, top: i32, shift: i32| -> Result<()> {
            instances.push(ModuleInstance {
                name: instance.into(),
                definition: definition.into(),
                rotation: ModuleRotation::IDENTITY,
                translation: IVec3::new(0, y, 0),
            });
            for x in 0..PATCHES {
                main.try_add_block(Block::new([x, y, 0], BlockKind::Cube(CubeKind::ZXZ)))?;
                main.try_add_block(Block::new(
                    [x + shift, y, top],
                    BlockKind::Cube(CubeKind::ZXZ),
                ))?;
                connections.push(QuantumConnection::Input {
                    block: IVec3::new(x, y, 0),
                    input: InstancePort {
                        instance: instance.into(),
                        port: format!("q{x}_in"),
                    },
                    hadamard: false,
                });
                connections.push(QuantumConnection::Output {
                    output: InstancePort {
                        instance: instance.into(),
                        port: format!("q{x}_out"),
                    },
                    block: IVec3::new(x + shift, y, top),
                    hadamard: false,
                });
            }
            Ok(())
        };
    place("wiggle0", "WiggleLine", 0, top[0], 0)?;
    place("slide", "SlideLine", 1, top[1], 1)?;
    place("wiggle1", "WiggleLine", 2, top[0], 0)?;
    let main = BlockGraph::definition(
        "main",
        main,
        ModuleInterface::default(),
        instances,
        connections,
        vec![],
    );

    let graph = BlockGraph::from_definitions(vec![wiggle, slide, main])?;
    graph.validate()?;
    Ok(graph)
}
// [build-end]

fn main() -> Result {
    let graph = build_graph()?;
    graph.to_file("register-shift.blog")?;
    compile(&graph, 3)?.validate()?;
    Ok(())
}
