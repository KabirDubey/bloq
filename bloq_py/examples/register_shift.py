"""Three lines of two patches: the outer lines wiggle, the middle line slides."""

# [build-start]
import bloq

PATCHES = 2


def line(name, movement, stages):
    """One line. Each patch walks `stages` times by `movement` cells."""
    body = bloq.BlockGraph()
    inputs, outputs = {}, {}
    top = 2 * stages + 1
    for x in range(PATCHES):
        end_x = x + movement[0]
        body.add_block(bloq.Block((x, 0, 0), "Port", role="input", tag=f"q{x}_in"))
        for stage in range(stages):
            body.add_block(
                bloq.Block((x, 0, 1 + 2 * stage), bloq.BlockKind.walking("ZXZ", movement))
            )
        body.add_block(bloq.Block((end_x, 0, top), "Port", role="output", tag=f"q{x}_out"))
        body.add_pipe(bloq.Pipe((x, 0, 0), "+Z"))
        for stage in range(stages):
            body.add_pipe(bloq.Pipe((end_x, 0, 2 + 2 * stage), "+Z"))
        inputs[f"q{x}_in"] = (x, 0, 0)
        outputs[f"q{x}_out"] = (end_x, 0, top)
    return bloq.BlockGraph.definition(name, body, inputs=inputs, outputs=outputs)


def build_graph():
    # Two stacked in place walks of d + 1 rounds make 2d + 2 rounds, as long
    # as one slow slide of a whole cell.
    wiggle = line("WiggleLine", (0, 0), 2)
    slide = line("SlideLine", (1, 0), 1)
    main = bloq.BlockGraph()
    for name, definition, y, top, shift in [
        ("wiggle0", "WiggleLine", 0, 5, 0),
        ("slide", "SlideLine", 1, 3, 1),
        ("wiggle1", "WiggleLine", 2, 5, 0),
    ]:
        main.add_instance(name, definition, (0, y, 0))
        for x in range(PATCHES):
            main.add_block(bloq.Block((x, y, 0), "ZXZ"))
            main.add_block(bloq.Block((x + shift, y, top), "ZXZ"))
            main.connect((x, y, 0), f"{name}.q{x}_in")
            main.connect(f"{name}.q{x}_out", (x + shift, y, top))
    return bloq.BlockGraph.from_definitions([wiggle, slide, main])
# [build-end]


if __name__ == "__main__":
    graph = build_graph()
    graph.validate()
    graph.save("register-shift.blog")
    bloq.compile(graph, distance=3).validate()
