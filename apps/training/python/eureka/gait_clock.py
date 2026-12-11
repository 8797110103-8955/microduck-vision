"""Use the two unused body-translation observation channels for a gait clock."""

import math


def clocked_body_command(env, command_name, period_steps):
    command = env.command_manager.get_command(command_name).clone()
    phase = (env.episode_length_buf % period_steps).to(command.dtype) * (math.tau / period_steps)
    command[:, 0] = phase.sin()
    command[:, 1] = phase.cos()
    return command


def configure_gait_clock(env, period_steps):
    for group in env.observations.values():
        term = group.terms["body_command"]
        term.func = clocked_body_command
        term.params = {**term.params, "period_steps": period_steps}


def clock_neutral_teacher(source):
    """Preserve the zero-command teacher action while learning the new channels."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load_model_from_string(source)
    sub, div, first, *_ = model.graph.node
    if (sub.op_type, div.op_type, first.op_type) != ("Sub", "Div", "Gemm"):
        raise ValueError("the gait clock needs a normalized walking actor")
    data = {value.name: value for value in model.graph.initializer}
    names = (sub.input[1], div.input[1], first.input[1], first.input[2])
    mean, scale, weights, bias = (numpy_helper.to_array(data[name]).copy() for name in names)
    slots = slice(55, 57)
    bias += weights[:, slots] @ (-mean[0, slots] / scale[0, slots])
    weights[:, slots] = 0
    mean[:, slots] = 0
    scale[:, slots] = 1
    for name, value in zip(names, (mean, scale, weights, bias), strict=True):
        data[name].CopyFrom(numpy_helper.from_array(value, name))
    return model.SerializeToString()
