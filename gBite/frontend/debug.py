from .graph import FxGraphLowering

def debug_instructions(gm, example_inputs):
    lowering = FxGraphLowering(gm, example_inputs, True)
    lowering.run()
    print(lowering.operations)
