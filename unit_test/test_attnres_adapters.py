import unittest
from unittest import mock

import torch
from torch import nn

from models.adapter_openai import AdapterTransformer
from models.adapter_radio import RadioImageEncoder
from models.utils import AdaptFormer, AttnResAdapterBlock, RMSNorm, block_attn_res


DIM = 4


class RecordingAdapter(nn.Module):
    def __init__(self, gain=0.3):
        super().__init__()
        self.gain = gain
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x.detach().clone())
        return self.gain * x


class DeterministicBlock(AttnResAdapterBlock):
    def __init__(
        self,
        *,
        use_adapter=True,
        use_attnres=True,
        block_size=4,
        layer_index=0,
        real_adapter=False,
    ):
        super().__init__(
            dim=DIM,
            block_size=block_size,
            layer_index=layer_index,
            use_attnres=use_attnres,
        )
        if use_adapter:
            self.adapter = (
                AdaptFormer(DIM, bottle_dim=3)
                if real_adapter
                else RecordingAdapter()
            )
        else:
            self.adapter = None
        self.attention_inputs = []
        self.mlp_inputs = []

    def _attention_residual(self, x, **kwargs):
        self.attention_inputs.append(x.detach().clone())
        return 0.1 * x

    def _mlp_residual(self, x, **kwargs):
        self.mlp_inputs.append(x.detach().clone())
        return -0.2 * x


class TrainableBranchBlock(AttnResAdapterBlock):
    def __init__(self):
        super().__init__(
            dim=DIM,
            block_size=4,
            layer_index=1,
            use_attnres=True,
        )
        self.attention = nn.Linear(DIM, DIM, bias=False)
        self.mlp = nn.Linear(DIM, DIM, bias=False)
        self.adapter = AdaptFormer(DIM, bottle_dim=3)
        with torch.no_grad():
            self.attention.weight.copy_(0.15 * torch.eye(DIM))
            self.mlp.weight.copy_(-0.1 * torch.eye(DIM))

    def _attention_residual(self, x, **kwargs):
        return self.attention(x)

    def _mlp_residual(self, x, **kwargs):
        return self.mlp(x)


class StatefulAdd(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, blocks, partial):
        return blocks, partial + self.value


class FakeRadioInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_generator = nn.Identity()
        self.blocks = nn.ModuleList([StatefulAdd(1.0)])
        self.norm = nn.Identity()
        self._attnres_installed = True
        self.final_res_proj = nn.Linear(DIM, 1, bias=False)
        self.final_res_norm = RMSNorm(DIM)
        self.final_res_scale = nn.Parameter(torch.zeros(1))


class AttnResAdapterTests(unittest.TestCase):
    def test_block_attn_res_returns_complete_state_for_layouts_and_dtypes(self):
        for shape in ((2, 3, DIM), (5, 2, DIM)):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                history_a = torch.full(shape, 2.0, dtype=dtype)
                history_b = torch.full(shape, 4.0, dtype=dtype)
                current = torch.full(shape, 9.0, dtype=dtype)
                proj = nn.Linear(DIM, 1, bias=False, dtype=dtype)
                nn.init.zeros_(proj.weight)

                result = block_attn_res(
                    [history_a, history_b], current, proj, RMSNorm(DIM)
                )

                expected = torch.full(shape, 5.0, dtype=dtype)
                self.assertEqual(result.shape, current.shape)
                self.assertEqual(result.dtype, current.dtype)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                self.assertFalse(torch.equal(result, expected - current))

    def test_zero_initialized_branches_preserve_native_residual_block(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, DIM)
        history = torch.randn_like(x)
        block = DeterministicBlock(real_adapter=True)

        native_after_attention = x + block._attention_residual(x)
        expected = native_after_attention + block._mlp_residual(
            native_after_attention
        )
        block.attention_inputs.clear()
        block.mlp_inputs.clear()

        returned_blocks, result = block([history], x)

        torch.testing.assert_close(result, expected)
        self.assertEqual(block.attn_res_scale.item(), 0.0)
        self.assertEqual(block.mlp_res_scale.item(), 0.0)
        self.assertEqual(torch.count_nonzero(block.adapter.up_proj.weight), 0)
        self.assertEqual(torch.count_nonzero(block.adapter.up_proj.bias), 0)
        self.assertIs(returned_blocks[-1], x)

    def test_forward_uses_raw_delta_formula_pre_sublayer_inputs_and_no_duplicate_boundary(self):
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, DIM) / 10
        history = torch.full_like(x, -7.0)
        block = DeterministicBlock(layer_index=0)
        block.attn_res_scale.data.fill_(2.0)
        block.mlp_res_scale.data.fill_(-1.5)
        calls = []

        def fake_attn_res(blocks, partial, proj, norm):
            calls.append(
                {
                    "blocks": [source.detach().clone() for source in blocks],
                    "partial": partial.detach().clone(),
                    "proj": proj,
                }
            )
            if proj is block.attn_res_proj:
                return partial + 4.0
            if proj is block.mlp_res_proj:
                return partial - 2.0
            raise AssertionError("unexpected AttnRes projection")

        with mock.patch("models.utils.block_attn_res", side_effect=fake_attn_res):
            returned_blocks, result = block([history], x)

        after_attention = x + 0.1 * x + 2.0 * 4.0
        expected = (
            after_attention
            - 0.2 * after_attention
            + (-1.5) * (-2.0)
            + 0.3 * after_attention
        )
        torch.testing.assert_close(result, expected)

        self.assertEqual(len(calls), 2)
        self.assertEqual(len(calls[0]["blocks"]), 1)
        torch.testing.assert_close(calls[0]["blocks"][0], history)
        torch.testing.assert_close(calls[0]["partial"], x)
        self.assertIs(calls[0]["proj"], block.attn_res_proj)

        self.assertEqual(len(calls[1]["blocks"]), 2)
        torch.testing.assert_close(calls[1]["blocks"][0], history)
        torch.testing.assert_close(calls[1]["blocks"][1], x)
        torch.testing.assert_close(calls[1]["partial"], after_attention)
        self.assertIs(calls[1]["proj"], block.mlp_res_proj)

        torch.testing.assert_close(block.attention_inputs[0], x)
        torch.testing.assert_close(block.mlp_inputs[0], after_attention)
        torch.testing.assert_close(block.adapter.inputs[0], after_attention)
        self.assertEqual(len(returned_blocks), 2)
        torch.testing.assert_close(returned_blocks[0], history)
        self.assertIs(returned_blocks[1], x)


    def test_adapter_and_attnres_switches_are_independent(self):
        for use_adapter in (False, True):
            for use_attnres in (False, True):
                block = DeterministicBlock(
                    use_adapter=use_adapter,
                    use_attnres=use_attnres,
                )
                x = torch.randn(2, 3, DIM)

                _, result = block([], x)

                self.assertEqual(result.shape, x.shape)
                self.assertEqual((block.adapter is not None), use_adapter)
                has_attnres_params = any(
                    "_res_" in name for name, _ in block.named_parameters()
                )
                self.assertEqual(has_attnres_params, use_attnres)


    def test_zero_block_size_disables_attnres_parameters(self):
        block = DeterministicBlock(use_attnres=True, block_size=0)

        self.assertFalse(block.use_attnres)
        self.assertFalse(any("_res_" in name for name, _ in block.named_parameters()))


    def test_zero_gates_then_branch_parameters_receive_gradients_after_one_step(self):
        torch.manual_seed(11)
        block = TrainableBranchBlock()
        x = torch.randn(2, 3, DIM)
        history = torch.randn_like(x) + 2.0
        target = torch.randn_like(x)
        branch_parameters = [
            parameter
            for name, parameter in block.named_parameters()
            if "_res_" in name or ".adapter." in f".{name}."
        ]
        optimizer = torch.optim.SGD(branch_parameters, lr=0.2)

        _, result = block([history], x)
        (result * target).sum().backward()

        self.assertGreater(block.attn_res_scale.grad.abs().item(), 0)
        self.assertGreater(block.mlp_res_scale.grad.abs().item(), 0)
        self.assertGreater(block.adapter.up_proj.weight.grad.norm().item(), 0)
        self.assertEqual(block.attn_res_proj.weight.grad.norm().item(), 0)
        self.assertEqual(block.mlp_res_proj.weight.grad.norm().item(), 0)
        self.assertEqual(block.adapter.down_proj.weight.grad.norm().item(), 0)
        self.assertEqual(block.adapter.scale.grad.abs().item(), 0)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        _, result = block([history], x)
        (result * target).sum().backward()

        self.assertGreater(block.attn_res_proj.weight.grad.norm().item(), 0)
        self.assertGreater(block.mlp_res_proj.weight.grad.norm().item(), 0)
        self.assertGreater(block.adapter.down_proj.weight.grad.norm().item(), 0)
        self.assertGreater(block.adapter.scale.grad.abs().item(), 0)


def _make_openai_final_aggregator():
    transformer = AdapterTransformer.__new__(AdapterTransformer)
    nn.Module.__init__(transformer)
    transformer.use_attnres = True
    transformer.resblocks = nn.ModuleList([StatefulAdd(1.0)])
    transformer.final_res_proj = nn.Linear(DIM, 1, bias=False)
    transformer.final_res_norm = RMSNorm(DIM)
    transformer.final_res_scale = nn.Parameter(torch.zeros(1))
    return transformer


class FinalAggregationTests(unittest.TestCase):
    def test_openai_final_aggregation_uses_raw_delta(self):
        for scale in (0.0, 1.75):
            transformer = _make_openai_final_aggregator()
            transformer.final_res_scale.data.fill_(scale)
            x = torch.randn(2, 3, DIM)

            with mock.patch(
                "models.adapter_openai.block_attn_res",
                side_effect=lambda blocks, partial, proj, norm: partial + 3.0,
            ):
                result = transformer(x)

            expected_partial = x + 1.0
            torch.testing.assert_close(result, expected_partial + scale * 3.0)
            self.assertNotIn("attnres_layout_version", transformer.state_dict())


    def test_radio_final_aggregation_uses_raw_delta(self):
        for scale in (0.0, -1.25):
            inner = FakeRadioInner()
            inner.final_res_scale.data.fill_(scale)
            RadioImageEncoder._install_stateful_forward(inner)
            x = torch.randn(2, 3, DIM)

            with mock.patch(
                "models.adapter_radio.block_attn_res",
                side_effect=lambda blocks, partial, proj, norm: partial - 2.0,
            ):
                result = inner.forward_features(x)

            expected_partial = x + 1.0
            torch.testing.assert_close(result, expected_partial + scale * (-2.0))
            self.assertNotIn("attnres_layout_version", inner.state_dict())


if __name__ == "__main__":
    unittest.main()
