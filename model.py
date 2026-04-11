import torch
from torch import nn
from torch.nn import functional as F
from timm.models.layers import DropPath
from thop import profile

class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]

class HARF(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 1)
        self.conv3 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)  # DW
        self.conv5 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)  # DW
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        f1 = self.conv1(x)
        f3 = self.conv3(f1)
        f5 = self.conv5(f3)
        # 融合
        combined = f1 + f3 + f5

        # 空间注意力
        avg_out = torch.mean(combined, dim=1, keepdim=True)
        max_out, _ = torch.max(combined, dim=1, keepdim=True)
        attn = self.spatial_attn(torch.cat([avg_out, max_out], dim=1))

        return self.proj(combined * attn)


class Gated_SMD(nn.Module):

    def __init__(self, dim, expansion_ratio=2.66):
        # expansion_ratio 设为 2.66 是为了保持参数量与普通 FFN (ratio=4) 相近
        super().__init__()
        hidden_dim = int(dim * expansion_ratio)
        # 1. 投影层
        self.project_in = nn.Conv2d(dim, hidden_dim * 2, 1)
        # 2. Depthwise Conv
        # 3x3 卷积
        self.dwconv = nn.Conv2d(hidden_dim * 2, hidden_dim * 2, 3,
                                padding=1, groups=hidden_dim * 2)
        # 3. 激活函数
        self.act = nn.GELU()
        # 4. 投影输出
        self.project_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        x = self.project_in(x)
        x = self.dwconv(x)
        # 拆分为两部分
        x1, x2 = x.chunk(2, dim=1)
        # 门控机制：x1 激活后作为 x2 的权重
        x = self.act(x1) * x2
        x = self.project_out(x)
        return x

class CDSK_MetaBlock(nn.Module):
    def __init__(self, dim,drop_path=0.):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.token_mixer = HARF(dim)
        self.norm2 = LayerNorm(dim)
        self.channel_mixer = Gated_SMD(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path(self.token_mixer(self.norm1(x)))
        x = x + self.drop_path(self.channel_mixer(self.norm2(x)))
        return x


class hGSKNet (nn.Module):
    def __init__(self,
                 embed_dim=128,
                 num_classes=16,
                 ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(30, embed_dim, 3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU()
        )

        self.body = CDSK_MetaBlock(
            embed_dim
        )
        # Head
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        if x.dim() == 5: x = x.squeeze(1)
        x = self.stem(x)
        x = self.body(x)
        x = self.head(x)
        return x


def HGSKNet (dataset, emb_dim=128):
    classes_map = {
        'sa': 16, 'pu': 9, 'whulk': 9, 'whuhc': 16,
        'ip': 16, 'houston13': 15, 'whuhh': 22, 'QUH_TDW': 18
    }
    num_classes = classes_map.get(dataset, 9)

    model = hGSKNet(
        embed_dim=emb_dim,
        num_classes=num_classes,
    )
    return model


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input = torch.rand(1, 1, 30, 11, 11).to(device)
    model = HGSKNet(dataset='whuhh', emb_dim=128).cuda()
    output= model(input)
    print(output.size())
    flops, params = profile(model, inputs=(input,))
    print('Param:{} M' .format(params/1e6))
    print('Flops:{} M' .format(flops/1e6))

