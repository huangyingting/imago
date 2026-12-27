import torch
from torch._dynamo.symbolic_convert import TensorifyState

from imago import accel


def _compile(monkeypatch, fn, backend):
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    # compile_module compiles only on CUDA machines; fake one for that check
    # alone, so tracing still sees the real devices on a machine without a GPU.
    with monkeypatch.context() as patch:
        patch.setattr(accel.torch.cuda, "is_available", lambda: True)
        return accel.compile_module(fn, backend=backend)


def test_compile_module_falls_back_to_eager_on_lazy_compiler_failure(monkeypatch):
    def failing_backend(gm, example_inputs):
        raise RuntimeError("boom compiler")

    mod = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        mod.weight.copy_(torch.eye(4))
    compiled = _compile(monkeypatch, mod, failing_backend)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    out = compiled(x)
    torch.testing.assert_close(out, x)
    # Subsequent calls run eagerly without retrying the failed backend
    assert compiled.__dict__["_compiled"] is None
    torch.testing.assert_close(compiled(x), x)

    # Also verify non-Module callables (e.g. bound cached-step methods) fall back cleanly
    compiled_fn = _compile(monkeypatch, lambda t: t + 1.0, failing_backend)
    torch.testing.assert_close(compiled_fn(x), x + 1.0)
    assert compiled_fn._compiled_fn is None


class _Norm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def test_compiled_trace_ignores_floats_an_earlier_compile_specialized(monkeypatch):
    """Dynamo keeps the floats one trace had to specialize in a process-wide
    set; a later module numbering its floats the same way must still trace
    them as inputs, so its graph does not depend on what compiled before."""

    def trace(stale: tuple[str, ...] = ()) -> torch.fx.GraphModule:
        torch._dynamo.reset()
        for name in stale:
            TensorifyState.specialize(name)
        graphs = []

        def backend(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        _compile(monkeypatch, _Norm(), backend)(torch.randn(2, 8))
        return graphs[0]

    def float_inputs(gm: torch.fx.GraphModule) -> list[str]:
        return [
            str(node.meta["example_value"])
            for node in gm.graph.nodes
            if node.op == "call_method" and node.target == "item"
        ]

    try:
        fresh = float_inputs(trace())
        assert fresh
        assert float_inputs(trace(tuple(fresh))) == fresh
    finally:
        torch._dynamo.reset()


def test_blocks_with_a_layer_that_does_not_compile_stay_eager(monkeypatch):
    import torch
    from imago import accel

    class Eager(torch.nn.Linear):
        compiles = False

    compiled = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accel, "_compile_disabled", lambda: False)
    monkeypatch.setattr(accel, "compile_module", lambda block: compiled.append(block) or block)

    accel.compile_repeated_blocks(torch.nn.ModuleList([torch.nn.Sequential(Eager(2, 2))]))
    assert compiled == []
    accel.compile_repeated_blocks(torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(2, 2))]))
    assert len(compiled) == 1


def test_each_compile_and_block_layout_gets_its_own_forward(monkeypatch):
    """Blocks share a compiled-graph cache only with blocks of the same layout
    compiled in the same call, so what one model compiled never changes the
    graph another model's block runs."""
    import torch
    from imago import accel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accel, "_compile_disabled", lambda: False)
    monkeypatch.setattr(accel, "compile_module", lambda block: block)

    def blocks(*biases):
        return torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(2, 2, bias=bias)) for bias in biases])

    first = blocks(True, True, False)
    accel.compile_repeated_blocks(first)
    code = [block.forward.__func__.__code__ for block in first]
    assert code[0] is code[1] and code[0] is not code[2]
    second = blocks(True)
    accel.compile_repeated_blocks(second)
    assert second[0].forward.__func__.__code__ is not code[0]


def test_a_block_forward_copy_keeps_keyword_only_defaults(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accel, "_compile_disabled", lambda: False)
    monkeypatch.setattr(accel, "compile_module", lambda block: block)

    class Block(torch.nn.Module):
        def forward(self, x, scale=2, *, shift=1):
            return x * scale + shift

    blocks = torch.nn.ModuleList([Block()])
    accel.compile_repeated_blocks(blocks)
    assert blocks[0].forward.__func__.__code__ is not Block.forward.__code__
    assert blocks[0](torch.ones(1)).item() == 3
    assert blocks[0](torch.ones(1), shift=0).item() == 2


def test_a_repeated_method_compiles_per_call_and_layout(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accel, "_compile_disabled", lambda: False)
    monkeypatch.setattr(accel, "compile_module", lambda method: method)

    class Block(torch.nn.Module):
        def __init__(self, bias):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2, bias=bias)

        def step(self, x, *, scale=1.0):
            return self.linear(x) * scale

    blocks = torch.nn.ModuleList([Block(True), Block(True), Block(False)])
    accel.compile_repeated_method(blocks, "step", "compiled_step")
    code = [block.compiled_step.__func__.__code__ for block in blocks]
    assert code[0] is code[1] and code[0] is not code[2] and code[0] is not Block.step.__code__
    assert blocks[0].compiled_step.__self__ is blocks[0]
    x = torch.ones(1, 2)
    assert torch.equal(blocks[2].compiled_step(x, scale=2.0), blocks[2].step(x, scale=2.0))
