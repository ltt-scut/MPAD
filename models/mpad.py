import torch
import torch.nn as nn
from functools import partial
import time

from dinov1.utils import trunc_normal_
from .uad import MPAD
from models import vit_encoder
from .vision_transformer import Aggregation_Block, Masked_Prototype_Block


def get_model(args, device):

    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    encoder = vit_encoder.load(args.encoder)

    if 'small' in args.encoder:
        embed_dim, num_heads = 384, 6
    elif 'base' in args.encoder:
        embed_dim, num_heads = 768, 12
    elif 'large' in args.encoder:
        embed_dim, num_heads = 1024, 16
        target_layers = [4, 6, 8, 10, 12, 14, 16, 18]
    else:
        raise "Architecture not in small, base, large."

    # Model Preparation
    MPG_Decoder = []
    INP_Extractor = []
    INP = nn.ParameterList(
        [nn.Parameter(torch.randn(args.INP_num, embed_dim))
         for _ in range(1)])


    # INP Extractor
    for i in range(1):
        blk = Aggregation_Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                                qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))
        INP_Extractor.append(blk)

    INP_Extractor = nn.ModuleList(INP_Extractor)

    # MPG_Decoder
    for i in range(8):
        blk = Masked_Prototype_Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                              qkv_bias=True, inp_mask=args.inp_mask, norm_layer=partial(nn.LayerNorm, eps=1e-8))
        MPG_Decoder.append(blk)

    MPG_Decoder = nn.ModuleList(MPG_Decoder)

    model = MPAD(encoder=encoder, aggregation=INP_Extractor
                       , decoder=MPG_Decoder,
                       target_layers=target_layers, remove_class_token=True, fuse_layer_encoder=fuse_layer_encoder,
                       fuse_layer_decoder=fuse_layer_decoder,
                       prototype_token=INP,
                    )

    model = model.to(device)
    trainable = nn.ModuleList([MPG_Decoder, INP_Extractor, INP])

    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    return model, trainable


def get_timepc():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


if __name__ == '__main__':
    import argparse
    from fvcore.nn import FlopCountAnalysis, flop_count_table, parameter_count
    from ptflops import get_model_complexity_info

    parser = argparse.ArgumentParser(description='Measure MPAD model complexity.')
    parser.add_argument('--encoder', type=str, choices=vit_encoder.ENCODERS, default='dinov2reg_vit_small_14')
    parser.add_argument('--crop_size', type=int, choices=(392,), default=392)
    parser.add_argument('--INP_num', type=int, default=32)
    parser.add_argument('--inp_mask', type=float, default=0.2)
    args = parser.parse_args()

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    net, _ = get_model(args, device)
    bs = 1
    reso = args.crop_size
    x = torch.randn(bs, 3, reso, reso, device=device)
    net.eval()

    Flops = FlopCountAnalysis(net, x)
    print(flop_count_table(Flops, max_depth=5))
    flops = Flops.total() / bs / 1e9
    params = parameter_count(net)[''] / 1e6
    with torch.no_grad():
        pre_cnt, cnt = 5, 10
        for _ in range(pre_cnt):
            net(x)
        t_s = get_timepc()
        for _ in range(cnt):
            net(x)
        t_e = get_timepc()
    print(f'Device: {device}')
    print('[GFLOPs: {:>6.3f}G]\t[Params: {:>6.3f}M]\t[Speed: {:>7.3f}]\n'.format(
        flops, params, bs * cnt / (t_e - t_s)))

    macs, params = get_model_complexity_info(net, (3, reso, reso), print_per_layer_stat=False)
    print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
    print('{:<30}  {:<8}'.format('Number of parameters: ', params))
