from torch import nn
import torch
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np

from .ASRM import ASRM
from .SCFM import SCFM, CAB, SAB
from .base_model import BaseNetwork
from .network import *
from .spectral_norm import use_spectral_norm
# from spectral_norm import use_spectral_norm
# from network import *
# from base_model import BaseNetwork
from .encoder.PVTv2 import pvt_v2_b2

class BaseNetwork(nn.Module):
    def __init__(self):
        super(BaseNetwork, self).__init__()

    def print_network(self):
        if isinstance(self, list):
            self = self[0]
        num_params = 0
        for param in self.parameters():
            num_params += param.numel()
        print('Network [%s] was created. Total number of parameters: %.1f million. '
              'To see the architecture, do print(network).' % (type(self).__name__, num_params / 1000000))

    def init_weights(self, init_type='normal', gain=0.02):
        '''
        initialize network's weights
        init_type: normal | xavier | kaiming | orthogonal
        https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/9451e70673400885567d08a9e97ade2524c700d0/models/networks.py#L39
        '''
        def init_func(m):
            classname = m.__class__.__name__
            if classname.find('InstanceNorm2d') != -1:
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.constant_(m.weight.data, 1.0)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
                if init_type == 'normal':
                    nn.init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    nn.init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'xavier_uniform':
                    nn.init.xavier_uniform_(m.weight.data, gain=1.0)
                elif init_type == 'kaiming':
                    nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    nn.init.orthogonal_(m.weight.data, gain=gain)
                elif init_type == 'none':  # uses pytorch's default init method
                    m.reset_parameters()
                else:
                    raise NotImplementedError(
                        'initialization method [%s] is not implemented' % init_type)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

        self.apply(init_func)

        # propagate to children
        for m in self.children():
            if hasattr(m, 'init_weights'):
                m.init_weights(init_type, gain)

class Decoder(nn.Module):
    def __init__(self, in_channel_high, in_channel_low, out_channel):
        super().__init__()

        in_channel_all = in_channel_low + in_channel_high

        self.conv = nn.Sequential(
            nn.Conv2d(in_channel_all, out_channel, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(True),
        )
    def forward(self, low, high):
        low = F.interpolate(low, scale_factor=2, mode='bilinear')

        fusion = torch.cat([low, high], dim=1)

        out = self.conv(fusion)
        return out

# Flow-guided Semantic Adaptive Alignment Network for Serial Section Microscopy Image Inpainting
class FSAANet(BaseNetwork):
    def __init__(self, inc1 = 3, inc2 = 4, pvt_pretrain = True):
        super(FSAANet, self).__init__()

        # backbone
        # self.backbone = pvt_v2_b2()
        # if pvt_pretrain:
        #     path = 'pvt_v2_b2.pth'
        #     save_model = torch.load(path)
        #     model_dict = self.backbone.state_dict()
        #     state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
        #     model_dict.update(state_dict)
        #     self.backbone.load_state_dict(model_dict)

        # DOWN
        self.dconv1 = Conv(inc1 * 3, 32)
        self.dconv2 = Conv(inc2, 32)
        self.dconv01_1 = DownConv(32, 64)
        self.agg01 = AggregateBlock(64)
        self.dconv01_2 = DownConv(32, 64)
        self.dconv02_1 = DownConv(64, 128)
        self.dconv02_2 = DownConv(64, 128)
        self.agg02 = AggregateBlock(128)
        self.dconv03_1 = DownConv(128, 256)
        self.dconv03_2 = DownConv(128, 256)
        self.agg03 = AggregateBlock(256)
        self.dconv04_1 = DownConv(256, 512)
        self.dconv04_2 = DownConv(256, 512)
        self.agg04 = AggregateBlock(512)
        self.dconv05_1 = DownConv(512, 512)
        self.dconv05_2 = DownConv(512, 512)

        # UP
        self.upconv1 = UpConv(512 * 2, 512)
        self.atte1 = ContextualAttention(ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10., n_down=4, fuse=True)

        self.upconv2 = UpConv(512 * 3, 256)
        self.atte2 = ContextualAttention(ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10., n_down=3, fuse=True)

        self.upconv3 = UpConv(256 * 3, 128)
        self.atte3 = ContextualAttention(ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10., n_down=2, fuse=True)

        self.upconv4 = UpConv(128 * 3, 64)
        self.atte4 = ContextualAttention(ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10., n_down=1, fuse=True)

        self.upconv5 = UpConv(64 * 3, 32)
        self.out = Up(32 * 3, 3)


        self.SCFM64 = SCFM(in_channel=64)
        self.SCFM128 = SCFM(in_channel=128)
        self.SCFM256 = SCFM(in_channel=256)
        self.SCFM512 = SCFM(in_channel=512)

        self.CAB64 = CAB(in_channel=64, out_channel=64)
        self.CAB128 = CAB(in_channel=128, out_channel=128)
        self.CAB256 = CAB(in_channel=256, out_channel=256)
        self.CAB512 = CAB(in_channel=512, out_channel=512)
        self.SAB = SAB()

        self.ConvDown1024 = Conv(1024, 512)
        self.ConvDown640 = Conv(640, 256)
        self.ConvDown256 = Conv(256, 128)
        self.ConvDown128 = Conv(128, 64)

        self.ASRM1 = ASRM(64)
        self.ASRM2 = ASRM(128)
        self.ASRM3 = ASRM(256)
        self.ASRM4 = ASRM(512)

        
    def forward(self, warp_img, mask_img, mask):
        down1 = self.dconv1(warp_img)
        down2 = self.dconv2(torch.cat([mask_img, mask], 1))
        down1_1 = self.dconv01_1(down1)
        down1_1 = self.agg01(down1_1) + self.SAB(down1_1 + down1_1 * self.CAB64(down1_1))
        down1_2 = self.dconv01_2(down2)
        down1_2 = down1_2 + self.SAB(down1_2 + down1_2 * self.CAB64(down1_2))
        self.SCFM64(down1_1, down1_2)

        down2_1 = self.dconv02_1(down1_1)
        down2_1 = self.agg02(down2_1) + self.SAB(down2_1 + down2_1 * self.CAB128(down2_1))
        down2_2 = self.dconv02_2(down1_2)
        down2_2 = down2_2 + self.SAB(down2_2 + down2_2 * self.CAB128(down2_2))
        self.SCFM128(down2_1, down2_2)

        down3_1 = self.dconv03_1(down2_1)
        down3_1 = self.agg03(down3_1) + self.SAB(down3_1 + down3_1 * self.CAB256(down3_1))
        down3_2 = self.dconv03_2(down2_2)
        down3_2 = down3_2 + self.SAB(down3_2 + down3_2 * self.CAB256(down3_2))
        self.SCFM256(down3_1, down3_2)

        down4_1 = self.dconv04_1(down3_1)
        down4_1 = self.agg04(down4_1) + self.SAB(down4_1 + down4_1 * self.CAB512(down4_1))
        down4_2 = self.dconv04_2(down3_2)
        down4_2 = down4_2 + self.SAB(down4_2 + down4_2 * self.CAB512(down4_2))
        self.SCFM512(down4_1, down4_2)

        down5_1 = self.dconv05_1(down4_1)
        down5_2 = self.dconv05_2(down4_2)

        up5 = self.upconv1(torch.cat([down5_1, down5_2], 1))
        # up5 = self.ASRM4(up5)
        up5 = F.interpolate(up5, scale_factor=2, mode='bilinear', align_corners=True)
        up5, flow5 = self.atte1(up5, up5, mask)

        up4 = self.upconv2(torch.cat([down4_1, down4_2, up5], 1))
        # up4 = self.ASRM3(up4)
        up4 = F.interpolate(up4, scale_factor=2, mode='bilinear', align_corners=True)
        up4, flow4 = self.atte2(up4, up4, mask)

        up3 = self.upconv3(torch.cat([down3_1, down3_2, up4], 1))
        # up3 = self.ASRM2(up3)
        up3 = F.interpolate(up3, scale_factor=2, mode='bilinear', align_corners=True)
        up3, flow3 = self.atte3(up3, up3, mask)

        up2 = self.upconv4(torch.cat([down2_1, down2_2, up3], 1))
        # up2 = self.ASRM1(up2)
        up2 = F.interpolate(up2, scale_factor=2, mode='bilinear', align_corners=True)
        up2, flow2 = self.atte4(up2, up2, mask)

        up1 = self.upconv5(torch.cat([down1_1, down1_2, up2], 1))
        up1 = F.interpolate(up1, scale_factor=2, mode='bilinear', align_corners=True)

        out = self.out(torch.cat([down1, up1, down2], 1))

        return out

class Discriminator(BaseNetwork):
    def __init__(self, in_channels=3, use_sigmoid=False, use_sn=True, init_weights=True):
        super(Discriminator, self).__init__()
        self.use_sigmoid = use_sigmoid
        cnum = 64
        self.encoder = nn.Sequential(
        use_spectral_norm(nn.Conv2d(in_channels=in_channels, out_channels=cnum,
            kernel_size=5, stride=2, padding=1, bias=False), use_sn=use_sn),
        nn.LeakyReLU(0.2, inplace=True),

        use_spectral_norm(nn.Conv2d(in_channels=cnum, out_channels=cnum*2,
            kernel_size=5, stride=2, padding=1, bias=False), use_sn=use_sn),
        nn.LeakyReLU(0.2, inplace=True),
        
        use_spectral_norm(nn.Conv2d(in_channels=cnum*2, out_channels=cnum*4,
            kernel_size=5, stride=2, padding=1, bias=False), use_sn=use_sn),
        nn.LeakyReLU(0.2, inplace=True),

        use_spectral_norm(nn.Conv2d(in_channels=cnum*4, out_channels=cnum*8,
            kernel_size=5, stride=1, padding=1, bias=False), use_sn=use_sn),
        nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Conv2d(in_channels=cnum*8, out_channels=1, kernel_size=5, stride=1, padding=1)
        if init_weights:
            self.init_weights()


    def forward(self, x):
        x = self.encoder(x)
        label_x = self.classifier(x)
        if self.use_sigmoid:
            label_x = torch.sigmoid(label_x)
        return label_x
