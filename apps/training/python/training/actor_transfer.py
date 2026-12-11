"""Copy a compatible deployed ONNX actor and verify its inference on CPU."""

from copy import deepcopy


def transfer_onnx_actor(actor, source, observations):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    model = onnx.load_model_from_string(source)
    nodes = list(model.graph.node)
    if [node.op_type for node in nodes] != ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]:
        raise ValueError("unsupported teacher network for walking initialization")
    weights = {item.name: onnx.numpy_helper.to_array(item).copy() for item in model.graph.initializer}
    mean, divide = (weights[node.input[1]] for node in nodes[:2])
    normalizer = actor.obs_normalizer
    layers = [layer for layer in actor.mlp if isinstance(layer, torch.nn.Linear)]
    parameters = [weights[name] for node in nodes if node.op_type == "Gemm" for name in node.input[1:]]
    targets = [value for layer in layers for value in (layer.weight, layer.bias)]
    pairs = list(zip([normalizer._mean, normalizer._std, *targets], [mean, divide, *parameters], strict=True))
    if any(tuple(target.shape) != value.shape or not np.isfinite(value).all() for target, value in pairs):
        raise ValueError("teacher network weights do not match the trainable actor")
    if np.any(divide < normalizer.eps):
        raise ValueError("teacher normalization scale is too small")

    normalizer.until = 0
    with torch.no_grad():
        for target, parameter in pairs:
            target.copy_(torch.as_tensor(parameter, device=target.device))
        normalizer._std.sub_(normalizer.eps)
        normalizer._var.copy_(normalizer._std.square())
        # CUDA training can use lower-precision matrix math. Match deployment on CPU.
        transferred = deepcopy(actor.mlp).cpu()(deepcopy(normalizer).cpu()(torch.from_numpy(observations))).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(source, sess_options=options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    expected = np.concatenate([session.run(None, {name: row[None, :]})[0] for row in observations])
    error = float(np.max(np.abs(transferred - expected)))
    if not np.allclose(transferred, expected, atol=1e-5, rtol=1e-5):
        raise ValueError(f"transferred teacher actor does not reproduce the source graph: {error:g}")
    return expected, error
