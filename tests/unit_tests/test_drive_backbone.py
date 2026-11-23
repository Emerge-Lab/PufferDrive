import torch
from torch import nn

from pufferlib.ocean.torch import AutocastLayerNorm, DriveBackbone


def test_encode_and_pool_masks_padded_objects():
    backbone = object.__new__(DriveBackbone)
    backbone.mask_padded_features = True

    objects = torch.tensor(
        [
            [[1.0, 10.0], [2.0, 3.0], [100.0, 100.0], [200.0, 200.0]],
            [[300.0, 300.0], [400.0, 400.0], [500.0, 500.0], [600.0, 600.0]],
            [[4.0, 0.0], [-3.0, 7.0], [5.0, 1.0], [999.0, 999.0]],
        ]
    )
    valid_counts = torch.tensor([2, 0, 3])
    encoded_inputs = []

    def encoder(x):
        encoded_inputs.append(x)
        return x

    pooled = backbone._encode_and_pool(objects, valid_counts, encoder, 2)

    assert len(encoded_inputs) == 1
    torch.testing.assert_close(
        encoded_inputs[0],
        torch.tensor(
            [
                [1.0, 10.0],
                [2.0, 3.0],
                [4.0, 0.0],
                [-3.0, 7.0],
                [5.0, 1.0],
            ]
        ),
    )
    torch.testing.assert_close(
        pooled,
        torch.tensor(
            [
                [2.0, 10.0],
                [0.0, 0.0],
                [5.0, 7.0],
            ]
        ),
    )


def _encoder(activation_cls):
    backbone = object.__new__(DriveBackbone)
    nn.Module.__init__(backbone)
    backbone.encoder_layer_norm = True
    backbone.encoder_act_cls = activation_cls
    return backbone._create_encoder(6, 8)


def test_relu_encoders_norm_in_the_autocast_dtype_with_unchanged_keys():
    relu_encoder, tanh_encoder = _encoder(nn.ReLU), _encoder(nn.Tanh)
    assert type(relu_encoder[1]) is AutocastLayerNorm
    assert type(tanh_encoder[1]) is nn.LayerNorm
    assert list(relu_encoder.state_dict()) == list(tanh_encoder.state_dict())


def test_autocast_layer_norm_equals_layer_norm_without_autocast():
    torch.manual_seed(0)
    plain = nn.LayerNorm(8)
    autocast_norm = AutocastLayerNorm(8)
    autocast_norm.load_state_dict(plain.state_dict())
    x = torch.randn(32, 8)
    assert torch.equal(autocast_norm(x), plain(x))
