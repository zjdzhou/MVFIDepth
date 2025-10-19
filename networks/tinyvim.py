import os
import copy
import torch
import torch.nn as nn
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.layers import DropPath, trunc_normal_
from timm.models.registry import register_model
from timm.models.layers.helpers import to_2tuple
from networks.tvimblock import TViMBlock, Conv2d_BN, RepDW, FFN


def stem(in_chs, out_chs):
    """
    Stem Layer that is implemented by two layers of conv.
    Output: sequence of layers with final shape of [B, C, H/4, W/4]
    """
    return nn.Sequential(
        Conv2d_BN(in_chs, out_chs // 2, 3, 2, 1),
        nn.GELU(),
        Conv2d_BN(out_chs // 2, out_chs, 3, 2, 1),
        nn.GELU(), )


class Embedding(nn.Module):
    """
    Patch Embedding that is implemented by a layer of conv.
    Input: tensor in shape [B, C, H, W]
    Output: tensor in shape [B, C, H/stride, W/stride]
    """

    def __init__(self, patch_size=16, stride=2, padding=0,
                 in_chans=3, embed_dim=48):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        stride = to_2tuple(stride)
        padding = to_2tuple(padding)
        self.proj = Conv2d_BN(in_chans, embed_dim, patch_size, stride, padding)

    def forward(self, x):
        x = self.proj(x)
        return x


class LocalBlock(nn.Module):
    """
    Implementation of ConvEncoder with 3*3 and 1*1 convolutions.
    Input: tensor with shape [B, C, H, W]
    Output: tensor with shape [B, C, H, W]
    """

    def __init__(self, dim, hidden_dim=64, drop_path=0., use_layer_scale=True):
        super().__init__()
        self.dwconv = RepDW(dim)
        self.mlp = FFN(dim, hidden_dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. \
            else nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(dim).unsqueeze(-1).unsqueeze(-1), requires_grad=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = self.mlp(x)
        if self.use_layer_scale:
            x = input + self.drop_path(self.layer_scale * x)
        else:
            x = input + self.drop_path(x)
        return x


def Stage(dim, index, layers, mlp_ratio=4.,
          ssm_d_state=8, ssm_ratio=1.0, ssm_num=1,
          use_layer_scale=True, layer_scale_init_value=1e-5):
    """
    Implementation of each TinyViM
     stages.
    Input: tensor in shape [B, C, H, W]
    Output: tensor in shape [B, C, H, W]
    """
    blocks = []

    for block_idx in range(layers[index]):
        if layers[index] - block_idx <= ssm_num:
            blocks.append(
                TViMBlock(dim, ssm_d_state=ssm_d_state, ssm_ratio=ssm_ratio, ssm_conv_bias=False, index=index))

        else:
            if index == 2 and block_idx == layers[index] // 2:
                blocks.append(TViMBlock(dim, ssm_d_state=8, ssm_ratio=1.0, ssm_conv_bias=False, index=index))
            else:
                blocks.append(LocalBlock(dim=dim, hidden_dim=int(mlp_ratio * dim)))

    blocks = nn.Sequential(*blocks)
    return blocks


class TinyViM(nn.Module):

    def __init__(self, layers, embed_dims=None,
                 mlp_ratios=4, downsamples=None,
                 #   num_classes=1000,
                 down_patch_size=3, down_stride=2, down_pad=1,
                 use_layer_scale=True, layer_scale_init_value=1e-5,
                 fork_feat=False,
                 init_cfg=None,
                 pretrained=None,
                 ssm_num=1,
                 distillation=True,
                 **kwargs):
        super().__init__()

        #   if not fork_feat:
        #       self.num_classes = num_classes
        #   self.fork_feat = fork_feat

        self.patch_embed = stem(3, embed_dims[0])

        network = []
        for i in range(len(layers)):
            stage = Stage(embed_dims[i], i, layers, mlp_ratio=mlp_ratios,
                          use_layer_scale=use_layer_scale,
                          layer_scale_init_value=layer_scale_init_value,
                          ssm_num=ssm_num)
            network.append(stage)
            if i >= len(layers) - 1:
                break
            if downsamples[i] or embed_dims[i] != embed_dims[i + 1]:
                network.append(
                    Embedding(
                        patch_size=down_patch_size, stride=down_stride,
                        padding=down_pad,
                        in_chans=embed_dims[i], embed_dim=embed_dims[i + 1]
                    )
                )

        self.network = nn.ModuleList(network)

        self.out_indices = [0, 2, 4, 6]
        for i_emb, i_layer in enumerate(self.out_indices):
            if i_emb == 0 and os.environ.get('FORK_LAST3', None):
                layer = nn.Identity()
            else:
                layer = nn.BatchNorm2d(embed_dims[i_emb])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_tokens(self, x, x0):
        outs = [x0]
        for idx, block in enumerate(self.network):
            x = block(x)
            if idx in self.out_indices:
                norm_layer = getattr(self, f'norm{idx}')
                x_out = norm_layer(x)
                outs.append(x_out)

        return outs


    def forward(self, input_image):

        x = (input_image - 0.45) / 0.225
        x0 = self.patch_embed[1]((self.patch_embed[0](x)))
        x = self.patch_embed[3]((self.patch_embed[2](x0)))
        x = self.forward_tokens(x, x0)
        return x


def TinyViM_S(pretrained_weights_dir="", **kwargs):
    model = TinyViM(
        layers=[3, 3, 9, 6],
        embed_dims=[48, 64, 168, 224],
        downsamples=[True, True, True, True],
        vit_num=1,
        **kwargs)

    pretrained_weights_path = os.path.join(pretrained_weights_dir, "tinyvim_s_1000e.pth")
    if pretrained_weights_dir != "":
        assert os.path.exists(pretrained_weights_path), "weights file not exist."
        weights_dict = torch.load(pretrained_weights_path, map_location="cuda:0")
        weights_dict = weights_dict["model"] if "model" in weights_dict else weights_dict

        for k in list(weights_dict.keys()):
            if "classifier" in k:
                del weights_dict[k]
        model.load_state_dict(weights_dict, strict=False)


    model.num_ch_enc = [24, 48, 64, 168, 224]  # 48

    return model
