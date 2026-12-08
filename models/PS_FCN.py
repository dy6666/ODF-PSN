import torch
import torch.nn as nn
from torch.nn.init import kaiming_normal_
from . import model_utils
from . import CGAfusion as cga


class PreDo(nn.Module):
    def __init__(self, batchNorm, c_in, out_ch):
        super(PreDo, self).__init__()
        self.h_conv1 = model_utils.conv(batchNorm, c_in, 64,  k=3, stride=1, pad=1)
        self.h_conv2 = model_utils.conv(batchNorm, 64,  128,  k=3, stride=1, pad=1)

        self.l_conv1 = model_utils.conv(batchNorm, c_in, 64,  k=3, stride=1, pad=1)
        self.l_conv2 = model_utils.conv(batchNorm, 64,  128,  k=3, stride=1, pad=1)

        self.cga_fusion = cga.CGAFusion(128)

        self.conv1 = model_utils.conv(batchNorm, 128,  64,  k=3, stride=1, pad=1)
        self.conv2 = model_utils.conv(batchNorm, 64,  c_in,  k=3, stride=1, pad=1)

    def forward(self, x):
        h_img = x[0]
        l_img = x[1]
        out = self.h_conv1(h_img)
        h_out = self.h_conv2(out)

        out = self.l_conv1(l_img)
        l_out = self.l_conv2(out)

        out = self.cga_fusion(h_out, l_out)

        out = self.conv1(out)
        out_feat = self.conv2(out)

        return out_feat

class PreDo1(nn.Module):
    def __init__(self, batchNorm, c_in, out_ch):
        super(PreDo1, self).__init__()
        self.conv1 = model_utils.conv(batchNorm, c_in,  64,  k=3, stride=1, pad=1)
        self.conv2 = model_utils.conv(batchNorm, 64,   128,  k=3, stride=1, pad=1)
        self.conv3 = model_utils.conv(batchNorm, 128,  64,  k=3, stride=1, pad=1)
        self.conv4 = model_utils.conv(batchNorm, 64,  c_in,  k=3, stride=1, pad=1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        feat = self.conv4(out)
        return feat

class StageExtractor1(nn.Module):
    def __init__(self, batchNorm=False, c_in=3, other={}):
        super(StageExtractor1, self).__init__()
        self.other = other
        self.conv1 = model_utils.conv(batchNorm, 2 * c_in, 64,  k=3, stride=1, pad=1)
        self.conv2 = model_utils.conv(batchNorm, 64,  128,  k=3, stride=2, pad=1)
        self.conv3 = model_utils.conv(batchNorm, 128,  128, k=3, stride=1, pad=1)
        

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out_feat = self.conv3(out)
        n, c, h, w = out_feat.data.shape
        out_feat   = out_feat.view(-1)
        return out_feat, [n, c, h, w]

class StageExtractor2(nn.Module):
    def __init__(self, batchNorm=False, c_in=3, other={}):
        super(StageExtractor2, self).__init__()
        self.other = other
        self.conv1 = model_utils.conv(batchNorm, 256, 256,  k=3, stride=1, pad=1)
        self.conv2 = model_utils.conv(batchNorm, 256, 256,  k=3, stride=1, pad=1)
        self.conv3 = model_utils.deconv(256, 128)
        self.conv4 = model_utils.conv(batchNorm, 128, 128,  k=3, stride=1, pad=1)
        

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out_feat = self.conv4(out)
        n, c, h, w = out_feat.data.shape
        out_feat   = out_feat.view(-1)
        return out_feat, [n, c, h, w]

class Fusion(nn.Module):
    def __init__(self, batchNorm=False, other={}):
        super(Fusion, self).__init__()
        self.other = other
        self.conv1 = model_utils.conv(batchNorm, 256, 256,  k=3, stride=1, pad=1)
        self.conv2 = model_utils.conv(batchNorm, 256, 128,  k=3, stride=1, pad=1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        return out
    
class Regressor(nn.Module):
    def __init__(self, batchNorm=False, other={}): 
        super(Regressor, self).__init__()
        self.other   = other

        self.deconv1 = model_utils.conv(batchNorm, 128, 128,  k=3, stride=1, pad=1)

        self.deconv2 = model_utils.conv(batchNorm, 128, 256,  k=3, stride=2, pad=1)
        self.deconv3 = model_utils.conv(batchNorm, 256, 256,  k=3, stride=1, pad=1)

        self.deconv4 = model_utils.deconv(256, 128)
        self.deconv5 = model_utils.conv(batchNorm, 128, 64,  k=3, stride=1, pad=1)

        self.deconv6 = model_utils.conv(batchNorm, 64, 32,  k=3, stride=1, pad=1)
        self.est_normal= self._make_output(32, 3, k=3, stride=1, pad=1)
        self.other   = other

    def _make_output(self, cin, cout, k=3, stride=1, pad=1):
        return nn.Sequential(
               nn.Conv2d(cin, cout, kernel_size=k, stride=stride, padding=pad, bias=False))

    def forward(self, x):
        out = self.deconv1(x)
        out = self.deconv2(out)
        out = self.deconv3(out)
        out = self.deconv4(out)
        out = self.deconv5(out)
        out = self.deconv6(out)
        normal = self.est_normal(out)
        normal = torch.nn.functional.normalize(normal, 2, 1)

        return normal

class PS_FCN(nn.Module):
    def __init__(self, fuse_type='max', batchNorm=False, c_in=3, other={}):
        super(PS_FCN, self).__init__()
        self.predo      = PreDo(batchNorm, c_in, other)
        self.predo1     = PreDo1(batchNorm, c_in, other)
        self.extractor1 = StageExtractor1(batchNorm, c_in, other)
        self.extractor2 = StageExtractor2(batchNorm, c_in, other)
        self.regressor = Regressor(batchNorm, other)
        self.fusion = Fusion(batchNorm, other)
        self.c_in      = c_in
        self.fuse_type = fuse_type
        self.other = other
        self.p = 64

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                kaiming_normal_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        img = x[0]
        h_m = x[1]
        l_m = x[2]
        img_split = torch.split(img, 3, 1)
        h_ms = torch.split(h_m, 1, 1)
        l_ms = torch.split(l_m, 1, 1)
        del img, h_m, l_m
        if len(x) > 1: 
            light = x[3]
            light_split = torch.split(light, 3, 1)

        feat_fused = torch.Tensor()
        featss = []
        for i in range(len(img_split)):
            net_in1 = self.predo1(torch.cat((img_split[0], light_split[i]), 1))
            h_net_in = torch.cat([img_split[i] * h_ms[i].expand(-1, 3, -1, -1), light_split[i]], 1)
            l_net_in = torch.cat([img_split[i] * l_ms[i].expand(-1, 3, -1, -1), light_split[i]], 1)
            net_in = self.predo([h_net_in, l_net_in])
            feat, shape1 = self.extractor1(torch.cat((net_in1, net_in), 1))
            featss.append(feat)
            if i == 0:
                feat_fused = feat
            else:
                feat_fused, _ = torch.stack([feat_fused, feat], 1).max(1)
        max_fused = feat_fused.view(shape1[0], shape1[1], shape1[2], shape1[3])

        feats2 = torch.Tensor()
        h_feats = []
        for i in range(len(img_split)):
            feat = featss[i].view(shape1[0], shape1[1], shape1[2], shape1[3])
            feat = torch.cat((feat, max_fused), dim=1)
            feat, shape = self.extractor2(feat)
            feat = feat.view(shape[0], shape[1], shape[2], shape[3])
            h_feat = torch.zeros_like(feat)
            for j in range(0, 128, self.p):
                h_feat[:, j:j+self.p, :, :] = feat[:, j:j+self.p, :, :] * h_ms[i].expand(-1, self.p, -1, -1)
            h_feats.append(h_feat)
            feat = feat.view(-1)
            if i == 0:
                feats2 = feat
            else:
                feats2, _ = torch.stack([feats2, feat], 1).max(1)

        feats2 = feats2.view(shape[0], shape[1], shape[2], shape[3])
        feat2 = torch.Tensor()
        for i in range(len(img_split)):
            net_in = torch.cat([feats2, h_feats[i]], dim=1)
            feat = self.fusion(net_in).view(-1)
            if i == 0:
                feat2 = feat
            else:
                feat2, _ = torch.stack([feat2, feat], 1).max(1)

        max_fused1 = feat2.view(shape[0], shape[1], shape[2], shape[3])
        normal = self.regressor(max_fused1)
        return normal
