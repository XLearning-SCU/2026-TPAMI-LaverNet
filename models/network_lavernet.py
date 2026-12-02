import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    def __init__(self, num_feats, expand_factor=4):
        super(BasicBlock, self).__init__()
        self.proj = nn.Conv2d(num_feats, num_feats * expand_factor, 1, 1, 0)
        self.dw_conv = nn.Conv2d(num_feats * expand_factor, num_feats * expand_factor, 3, 1, 1, groups=num_feats * expand_factor)
        self.out_proj = nn.Conv2d(num_feats * expand_factor, num_feats, 1, 1, 0)
        self.act = nn.GELU()
        
    def forward(self, x):
        out = self.proj(x)
        out = self.act(out)
        out = self.dw_conv(out)
        out = self.act(out)
        out = self.out_proj(out)
        return out + x
    
class ResidualBlock(nn.Module):
    def __init__(self, num_feats):
        super(ResidualBlock, self).__init__()
        self.act = nn.GELU()
        self.dw_conv = nn.Conv2d(num_feats, num_feats, 3, 1, 1, groups=num_feats)
        self.proj = nn.Conv2d(num_feats, num_feats, 1, 1, 0)
        
    def forward(self, x):
        out = self.proj(x)
        out = self.dw_conv(out)
        out = out + x
        out = self.act(out)
        
        return out
    
class DenseBlock(nn.Module):
    def __init__(self, num_feats):
        super(DenseBlock, self).__init__()
        self.rb1 = ResidualBlock(num_feats)
        self.rb2 = ResidualBlock(num_feats)
        self.rb3 = ResidualBlock(num_feats)
        self.proj1 = nn.Conv2d(num_feats, num_feats, 1, 1, 0)
        self.proj2 = nn.Conv2d(num_feats, num_feats, 1, 1, 0)
        self.proj3 = nn.Conv2d(num_feats, num_feats, 1, 1, 0)
        
        self.dw1 = nn.Conv2d(num_feats, num_feats, 3, 1, 1, groups=num_feats)
        self.conv = nn.Conv2d(num_feats * 4, num_feats, 1, 1, 0)
    
    def forward(self, x):
        out1 = self.rb1(x)
        res1 = self.proj1(x)
        
        out2 = self.rb2(out1)
        res2 = self.proj2(out1)
        
        out3 = self.rb3(out2)
        res3 = self.proj3(out2)
        
        out3 = self.dw1(out3)
        out3 = torch.cat([out3, res3, res2, res1], dim=1)
        out3 = self.conv(out3)
        out3 = out3 + x
        
        return out3
    
class Block(nn.Module):
    def __init__(self, num_feats):
        super(Block, self).__init__()
        self.block1 = DenseBlock(num_feats)
        self.block2 = DenseBlock(num_feats)
        self.conv = nn.Conv2d(num_feats*2, num_feats, 3, 1, 1)
        
    def forward(self, x):
        out1 = self.block1(x)
        out2 = self.block2(out1)
        out = torch.cat([out1, out2], dim=1)
        out = self.conv(out)
        return out
    
class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y
    
    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps

        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(1, keepdim=True)

        mean_gy = (g * y).mean(1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(dim=0), None
    
class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps
    
    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)

class Attn(nn.Module):
    def __init__(self, num_feats, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.t = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Sequential(nn.Conv2d(num_feats, num_feats * 3, 1, 1, 0),
                                 nn.Conv2d(num_feats * 3, num_feats * 3, 3, 1, 1, groups=num_feats * 3))
        self.d_proj = nn.Sequential(nn.Conv2d(num_feats, num_feats, 1, 1, 0),
                                    nn.Conv2d(num_feats, num_feats, 3, 1, 1))
        self.proj = nn.Conv2d(num_feats, num_feats, 1, 1, 0)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)
        d = self.d_proj(x)

        q = q.view(b, self.num_heads, c // self.num_heads, h * w)
        k = k.view(b, self.num_heads, c // self.num_heads, h * w)
        v = v.view(b, self.num_heads, c // self.num_heads, h * w)
        d = d.view(b, self.num_heads, c // self.num_heads, h * w)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        d = torch.nn.functional.normalize(d, dim=-1)

        qd = (q @ d.transpose(-2, -1)) * self.t
        kd = (k @ d.transpose(-2, -1)) * self.t

        attn = qd @ kd.transpose(-2, -1)

        attn = attn.softmax(dim=-1)
        
        out = attn @ v

        out = out.view(b, c, h, w)
        out = self.proj(out)

        return out
    
class FFN(nn.Module):
    def __init__(self, num_feats):
        super().__init__()
        self.proj_1 = nn.Conv2d(num_feats, num_feats * 2, 1, 1, 0)
        self.proj_2 = nn.Conv2d(num_feats, num_feats, 1, 1, 0)

    def forward(self, x):
        x = self.proj_1(x)
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * x2
        x = self.proj_2(x)

        return x
    
class AttnBlock(nn.Module):
    def __init__(self, num_feats, num_heads=4):
        super().__init__()
        self.norm1 = LayerNorm2d(num_feats)
        self.attn = Attn(num_feats, num_heads)

        self.norm2 = LayerNorm2d(num_feats)
        self.ffn = FFN(num_feats)
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        
        return x

class SelectiveUpdate(nn.Module):
    def __init__(self, num_feats):
        super().__init__()
        self.value_conv = nn.Sequential(nn.Conv2d(num_feats, num_feats, 1, 1, 0),
                                        nn.GELU(),
                                        nn.Conv2d(num_feats, num_feats, 1, 1, 0))
        self.gate_conv = nn.Sequential(nn.Conv2d(num_feats, num_feats, 3, 1, 1),
                                        nn.GELU(),
                                        nn.Conv2d(num_feats, num_feats, 3, 1, 1))
        
    def forward(self, x_t, s_prev):
        v_t = self.value_conv(x_t)
        g_t = torch.sigmoid(self.gate_conv(x_t))
        s_t = (1 - g_t) * s_prev + g_t * v_t
        return s_t
    
class LaverNet(nn.Module):
    def __init__(self, num_feats):
        super(LaverNet, self).__init__()
        self.num_feats = num_feats
        self.hidden_dim = num_feats
        
        self.cpu_cache_length = 50
        
        self.feat_extract = nn.Sequential(nn.Conv2d(3, num_feats, 3, 2, 1),
                                        nn.GELU())
        self.feat_extract_prompt = nn.ModuleList([Block(num_feats), AttnBlock(num_feats), Block(num_feats)])

        self.fusion = nn.Sequential(nn.Conv2d(2*num_feats, num_feats, 3, 1, 1),
                                    *[Block(num_feats), AttnBlock(num_feats), Block(num_feats), AttnBlock(num_feats), Block(num_feats), AttnBlock(num_feats)])
        
        self.prop = SelectiveUpdate(num_feats)
        
        self.upsample = nn.Sequential(nn.Conv2d(num_feats, num_feats * 4, 3, 1, 1),
                                        nn.PixelShuffle(2),
                                        nn.GELU())
        self.conv_last = nn.Conv2d(num_feats, 3, 3, 1, 1)
        
    def forward(self, x):
        b, t, c, h, w = x.shape
        
        self.cpu_cache = True if t > self.cpu_cache_length else False
        
        feats = x.new_zeros(b, t, self.num_feats, h//2, w//2)
        if self.cpu_cache:
            for i in range(t):
                feats[:, i] = self.feat_extract(x[:, i])
                for block in self.feat_extract_prompt:
                    feats[:, i] = block(feats[:, i])
                h, w = feats.shape[-2:]
                feats = feats.view(b, t, -1, h, w)
        else:
            feats = self.feat_extract(x.view(-1, c, h, w))
            for block in self.feat_extract_prompt:
                feats = block(feats)
            h, w = feats.shape[-2:]
            feats = feats.view(b, t, -1, h, w)
            
        feat_hidden = feats[:, 0, ...]
        feats_rec = []
        for i in range(t):
            feat_i = feats[:, i, ...]
            feat_i = torch.cat([feat_i, feat_hidden], dim=1)
            feat_i = self.fusion(feat_i)
            
            feat_hidden = self.prop(feat_i, feat_hidden)
            feats_rec.append(feat_i.cpu() if self.cpu_cache else feat_i)
        feats_rec = torch.stack(feats_rec, dim=1)
        
        del feat_hidden, feats, feat_i
        torch.cuda.empty_cache()
        
        hq_list = []
        for i in range(x.size(1)):
            feat_i = feats_rec[:, i]
            if self.cpu_cache:
                feat_i = feat_i.cuda()
            feat_i = self.upsample(feat_i)
            out_i = self.conv_last(feat_i)
            hq_list.append(out_i.cpu() if self.cpu_cache else out_i)

        hq = torch.stack(hq_list, dim=1)
        return hq.cuda()
    
