"""Model: shared CNN/ViT backbone over the four views, attention pooling + dual head."""
import os
import sys

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F
from torchvision import models
from torchvision.ops import DeformConv2d

CACHE_FILE = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints", "resnet18-f37072fd.pth")

# DINOv2 is used from a local clone + local checkpoint (no network access needed).
DINOV2_REPO = os.environ.get(
    "DINOV2_REPO",
    r"E:\wheat_LAI\wheat_LAI_project\Wheat_LAI_paper_debug_project"
    r"\vendor\torchhub\hub\facebookresearch_dinov2_main",
)
DINOV2_WEIGHTS = {
    "dinov2_vits14": r"E:\wheat_LAI\wheat_LAI_project\Wheat_LAI_paper_debug_project"
                     r"\vendor\torchhub\hub\checkpoints\dinov2_vits14_pretrain.pth",
}
DINOV2_PATCH = 14

# timm backbone name -> locally cached ImageNet checkpoint (torch.hub layout).
# Loading is attempted from disk first so experiments stay offline-reproducible;
# if the cached file is incompatible with the current timm version we fall back to
# timm's own pretrained weights (HuggingFace cache).
TIMM_LOCAL = {
    "resnet18": "resnet18-f37072fd.pth",
    "resnet34": "resnet34-333f7ec4.pth",
    "resnet50": None,
    "densenet121": "densenet121-a639ec97.pth",
    "efficientnet_b0": "efficientnet_b0_ra-3dd342df.pth",
    "efficientnet_b2": "efficientnet_b2_ra-bcdf34b7.pth",
    "mobilenetv3_large_100": "mobilenetv3_large_100_ra-f55367f5.pth",
    "levit_256": "LeViT-256-13b5763e.pth",
}
TORCH_HUB_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints")


def _swap_bn_to_gn(module, max_groups=32):
    """Replace every BatchNorm with GroupNorm, copying affine weights across.

    BN running statistics are estimated on the training site only, so they carry a
    site-specific prior. GroupNorm normalises within each sample, which removes that
    channel of domain information entirely -- useful as an ablation of the hypothesis
    that BN statistics drive the cross-site failure.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            channels = child.num_features
            groups = min(max_groups, channels)
            while groups > 1 and channels % groups != 0:
                groups -= 1
            gn = nn.GroupNorm(groups, channels, affine=child.affine)
            with torch.no_grad():
                if child.affine:
                    gn.weight.copy_(child.weight)
                    gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            _swap_bn_to_gn(child, max_groups)


def _load_timm_with_local_weights(name, pretrained, drop_path_rate=0.0):
    """Build a timm model with num_classes=0 and load cached weights when possible."""
    import timm

    def make(with_pretrained):
        return timm.create_model(name, pretrained=with_pretrained, num_classes=0,
                                 drop_path_rate=drop_path_rate)

    model = make(False)
    if not pretrained:
        return model
    filename = TIMM_LOCAL.get(name)
    if filename:
        path = os.path.join(TORCH_HUB_CACHE, filename)
        if os.path.exists(path):
            state = torch.load(path, map_location="cpu", weights_only=False)
            for key in ("state_dict", "model"):
                if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
            state = {k.replace("module.", ""): v for k, v in state.items()}
            try:
                model.load_state_dict(state, strict=True)
                return model
            except RuntimeError:
                model = make(False)
    # fall back to timm's own weights (cached under ~/.cache/huggingface after first use)
    return make(True)


class CNNTransformerBranch(nn.Module):
    """CNN feature map -> token sequence -> Transformer encoder -> pooled vector.

    The CNN still supplies local texture features (which is what a canopy-density
    task needs); the Transformer only re-models long-range relations between
    spatial positions. Tokens are aggressively downsampled (default 6x6 = 36) and
    the embedding is kept small (default 128) because the training set here is
    ~170 regions, far too little for a full ViT.
    """

    def __init__(self, in_ch, d_model=128, n_layers=1, n_heads=4, grid=6,
                 dropout=0.2, pool="mean"):
        super().__init__()
        self.project = nn.Conv2d(in_ch, d_model, kernel_size=1)
        self.grid = grid
        self.pool_mode = pool
        self.norm_in = nn.LayerNorm(d_model)
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm_out = nn.LayerNorm(d_model)
        self.cls = None
        if pool == "cls":
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls, std=0.02)
        self.out_dim = d_model

    def forward(self, feature_map):
        x = self.project(feature_map)
        x = F.adaptive_avg_pool2d(x, (self.grid, self.grid))
        tokens = x.flatten(2).transpose(1, 2)              # (B, grid^2, d)
        tokens = self.norm_in(tokens) + self.pos
        if self.cls is not None:
            cls = self.cls.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
        encoded = self.encoder(tokens)
        if self.cls is not None:
            return self.norm_out(encoded[:, 0])
        return self.norm_out(encoded.mean(dim=1))


class GeMPool(nn.Module):
    """Generalized-Mean pooling: (mean(x^p))^(1/p) over spatial dims.

    p=1 is average pooling, p->inf is max pooling. Canopy LAI is a coverage
    statistic: max pooling would latch onto a single bright leaf and average
    pooling dilutes dense regions with soil background, so a learnable middle
    ground (init p=3) is a cheap one-parameter change.
    """

    def __init__(self, p=3.0, learnable=True, coverage=False):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)), requires_grad=learnable)
        # coverage=True weights each spatial cell by the greenness of the pixels it
        # covers, so cells dominated by soil contribute less. Aimed specifically at
        # sparse canopies, where most of the quadrat is background.
        self.coverage = coverage

    def forward(self, feature_map, images=None):
        p = self.p.clamp(min=1.0, max=20.0)
        x = feature_map.clamp(min=1e-6).pow(p)
        if self.coverage and images is not None:
            weight = self._coverage_weight(images, feature_map.shape[-2:])
            return ((x * weight).sum(dim=(2, 3)) / weight.sum(dim=(2, 3)).clamp(min=1e-6)).pow(1.0 / p)
        return x.mean(dim=(2, 3)).pow(1.0 / p)

    @staticmethod
    def _coverage_weight(images, grid):
        """Greenness per spatial cell, normalised to sum to 1 over the grid."""
        r, g = images[:, 0], images[:, 1]
        greenness = (g - r).clamp(min=0.0).unsqueeze(1)          # (B, 1, H, W)
        pooled = F.adaptive_avg_pool2d(greenness, grid)          # (B, 1, h, w)
        return pooled / pooled.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)


class TimmBackbone(nn.Module):
    """Any timm classifier used as a frozen-or-finetuned feature extractor.

    num_features is queried with a dummy forward pass because several timm
    models report a value that does not match their pooled output width.

    Options that target a small-data regime:
      * drop_path_rate -- Stochastic Depth inside the MBConv blocks; regularises far
        more effectively than widening/dropout when the training set is tiny.
      * trainable_stages -- keep the first stages frozen and only adapt the later
        ones, which halves the number of parameters that can overfit.
      * spatial_attn -- replace global average pooling with a learned 1x1 attention
        map over the final feature grid. Canopy density lives in *where* the leaves
        are, which plain GAP throws away.
    """

    def __init__(self, name, pretrained=True, unfreeze=False, drop_path_rate=0.0,
                 trainable_stages=0, spatial_attn=False, pool_mode="avg", gem_p=3.0,
                 coverage_pool=False, grad_checkpoint=False, mil_dim=64, norm="bn",
                 freq_dim=0, bilinear_dim=0, bilinear_out=64, fpn_dim=0,
                 deform_refine=False, pretrained_path=""):
        super().__init__()
        self.net = _load_timm_with_local_weights(name, pretrained, drop_path_rate)
        # Optional domain-specific trunk initialisation (see pretrain_simclr.py).
        # Replaces ImageNet statistics with in-domain statistics, which is the only
        # way to weaken the site-specific prior identified in 5.12/5.32 without
        # collecting new labelled data.
        if pretrained_path:
            if not os.path.exists(pretrained_path):
                raise FileNotFoundError("pretrained_path not found: %s" % pretrained_path)
            _state = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            _state = _state.get("state_dict", _state) if isinstance(_state, dict) else _state
            missing, unexpected = self.net.load_state_dict(_state, strict=False)
            print("SSL init: loaded %s (missing=%d unexpected=%d)"
                  % (pretrained_path, len(missing), len(unexpected)))
        # GroupNorm ablation: BatchNorm's running statistics are site-specific, which
        # is one candidate explanation for the cross-site failure measured in 5.12.
        # GroupNorm normalises per sample, so it cannot encode a source-site prior.
        if norm == "gn":
            _swap_bn_to_gn(self.net)
        if trainable_stages > 0:
            stages = getattr(self.net, "blocks", None)
            if stages is None:
                raise ValueError("trainable_stages requires a block-based timm model")
            keep = list(range(len(stages) - trainable_stages, len(stages)))
            for param in self.net.parameters():
                param.requires_grad = False
            for i, block in enumerate(stages):
                if i in keep:
                    for param in block.parameters():
                        param.requires_grad = True
            for attr in ("conv_head", "bn2"):
                module = getattr(self.net, attr, None)
                if module is not None:
                    for param in module.parameters():
                        param.requires_grad = True
        elif not unfreeze:
            for param in self.net.parameters():
                param.requires_grad = False
        self.net.eval()
        self.spatial_attn = spatial_attn
        self.pool_mode = pool_mode
        with torch.no_grad():
            probe = self.net(torch.zeros(1, 3, 224, 224))
        self.feature_dim = int(probe.shape[-1])
        # width of the raw trunk map, before side branches widen feature_dim;
        # every module that consumes the feature map must use this, not feature_dim
        self.raw_dim = self.feature_dim
        self.attn_conv = None
        if spatial_attn:
            self.attn_conv = nn.Conv2d(self.feature_dim, 1, kernel_size=1)
        self.gem = GeMPool(gem_p, coverage=coverage_pool) if pool_mode == "gem" else None
        # Coverage-oriented "multiple instance" pooling. LAI is defined as the leaf
        # area per unit ground area, i.e. a fractional coverage, so instead of pooling
        # the whole feature map into one vector we score every spatial cell, expose
        # the mean score as an explicit coverage statistic, and average the cell
        # features weighted by that score. This gives the head a direct handle on the
        # area-fraction nature of the label instead of only a global texture summary.
        self.mil_proj = None
        self.mil_score = None
        self.mil_reduce = None
        if pool_mode == "mil":
            # mil_dim <= 0 keeps the full feature width, which changes *only* the
            # pooling operator (plus the extra coverage scalar). That isolates the
            # effect instead of also shrinking the regression head.
            if mil_dim > 0:
                self.mil_proj = nn.Conv2d(self.feature_dim, mil_dim, kernel_size=1)
                self.mil_reduce = mil_dim
                self.mil_score = nn.Conv2d(mil_dim, 1, kernel_size=1)
            else:
                self.mil_reduce = self.feature_dim
                self.mil_score = nn.Conv2d(self.feature_dim, 1, kernel_size=1)
            self.feature_dim = self.mil_reduce + 1    # pooled features + coverage scalar

        # --- frequency-domain side branch -------------------------------------
        # LAI is a coverage statistic: leaf edges generate high-frequency texture
        # while bare soil stays low-frequency, so the spectral energy distribution
        # carries information that the pretrained semantic filters were never asked
        # to preserve. A per-channel block-DCT magnitude vector is cheap (3x8x8) and
        # is added next to the pooled CNN feature, so the stable global average is
        # left untouched (destroying it caused three prior failures).
        self.freq_dim = int(freq_dim)
        self.freq = None
        if self.freq_dim > 0:
            self.freq = nn.Sequential(
                nn.Linear(3 * 64, 128), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(128, self.freq_dim),
            )
            self.feature_dim += self.freq_dim

        # --- second-order (compact bilinear) side branch ----------------------
        # Mean and GeM pooling only see first-order statistics. A normalised
        # autocorrelation of the channel responses captures feature *co-occurrence*,
        # which is what texture is. Kept as a small side channel (bilinear_dim^2 ->
        # bilinear_out) so the regression head keeps its usual width.
        self.bilinear_dim = int(bilinear_dim)
        self.bilinear = None
        if self.bilinear_dim > 0:
            self.bilinear = nn.Sequential(
                nn.Conv2d(self.raw_dim, self.bilinear_dim, kernel_size=1),
                nn.Linear(self.bilinear_dim * self.bilinear_dim, bilinear_out),
                nn.GELU(),
            )
            self.feature_dim += bilinear_out

        # --- finer-resolution (stride 16) side branch -------------------------
        # At 384 px the last stage is only 12x12 cells, so every cell already spans
        # ~32 px of canopy and cell-level coverage is coarse. EfficientNet-B2's block
        # 4 outputs a 24x24 (stride 16) map; pooling it separately and appending the
        # result adds finer spatial detail without touching the main pathway.
        self.fpn_dim = int(fpn_dim)
        self.fpn_conv = None
        self._fpn_capture = None
        self._fpn_handle = None
        if self.fpn_dim > 0:
            blocks = getattr(self.net, "blocks", None)
            if blocks is None or len(blocks) < 5:
                raise ValueError("fpn_dim requires a block-based timm model with >=5 blocks")
            probe_fpn = self._block_channels(blocks[4])
            self.fpn_conv = nn.Conv2d(probe_fpn, self.fpn_dim, kernel_size=1)
            self.feature_dim += self.fpn_dim

        # --- deformable refinement --------------------------------------------
        # 5.17 showed the model is sensitive to perspective distortion. A deformable
        # convolution lets the sampling grid adapt to the quadrat's actual geometry
        # instead of assuming a fixed rectangular grid. Implemented as a narrow
        # bottleneck with a residual so the parameter increase stays under 5%.
        self.deform_refine = bool(deform_refine)
        self.deform = None
        if self.deform_refine:
            inner = 96
            self.deform = nn.ModuleDict({
                "down": nn.Conv2d(self.raw_dim, inner, kernel_size=1),
                "offset": nn.Conv2d(inner, 18, kernel_size=3, padding=1),
                "conv": DeformConv2d(inner, inner, kernel_size=3, padding=1),
                "up": nn.Conv2d(inner, self.raw_dim, kernel_size=1),
            })
            nn.init.zeros_(self.deform["offset"].weight)
            nn.init.zeros_(self.deform["offset"].bias)
            nn.init.zeros_(self.deform["up"].weight)
            nn.init.zeros_(self.deform["up"].bias)

        # timm's own block-wise activation checkpointing: recompute block activations
        # in the backward pass instead of storing them. Numerically neutral, it only
        # trades compute for activation memory, which lets a batch that does not fit
        # in this machine's per-process CUDA budget still run.
        if grad_checkpoint and hasattr(self.net, "set_grad_checkpointing"):
            self.net.set_grad_checkpointing(True)

    @staticmethod
    def _block_channels(block):
        """Infer the output channel count of a timm block from its last norm/conv."""
        last = None
        for module in block.modules():
            if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
                last = module
        if isinstance(last, nn.Conv2d):
            return last.out_channels
        if isinstance(last, nn.BatchNorm2d):
            return last.num_features
        raise ValueError("cannot infer block output channels")

    def _capture_fpn(self, images):
        """Run the trunk once and keep block-4's stride-16 map on the side.

        timm's ``checkpoint_seq`` wraps the blocks in a way that suppresses forward
        hooks, so with activation checkpointing enabled the trunk is walked manually
        and each block is checkpointed individually. Numerics match
        ``forward_features`` exactly (same modules, same order).
        """
        net = self.net
        x = net.conv_stem(images)
        x = net.bn1(x)
        use_ckpt = bool(getattr(net, "grad_checkpointing", False)) and self.training
        fpn = None
        for i, block in enumerate(net.blocks):
            x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False) if use_ckpt else block(x)
            if i == 4:
                fpn = x
        x = net.conv_head(x)
        x = net.bn2(x)
        return x, fpn

    def _freq_vector(self, images):
        """Per-channel low-frequency 2-D FFT magnitude, used as an explicit texture cue."""
        x = F.adaptive_avg_pool2d(images, (16, 16))              # (B, 3, 16, 16)
        spec = torch.fft.rfft2(x, norm="ortho").abs()             # (B, 3, 16, 9)
        spec = spec[:, :, :8, :8]                                 # low-frequency block
        return spec.flatten(1)                                    # (B, 3*64)

    def _pool_map(self, feature_map, images):
        """Pool a (B, C, h, w) map with whichever operator the run selected."""
        if self.pool_mode == "gem":
            return self.gem(feature_map, images)
        if self.pool_mode == "mil":
            cell = F.relu(self.mil_proj(feature_map), inplace=False) if self.mil_proj is not None else feature_map
            score = torch.sigmoid(self.mil_score(cell))
            coverage = score.mean(dim=(2, 3))
            weight = score / score.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
            return torch.cat([(cell * weight).sum(dim=(2, 3)), coverage], dim=1)
        if self.spatial_attn:
            flat = feature_map.flatten(2)
            weight = F.softmax(self.attn_conv(feature_map).flatten(2), dim=-1)
            return (flat * weight).sum(-1)
        return F.adaptive_avg_pool2d(feature_map, 1).flatten(1)

    def forward(self, images):
        if self.fpn_conv is not None:
            feature_map, fpn_map = self._capture_fpn(images)
        else:
            feature_map, fpn_map = self.net.forward_features(images), None

        if self.deform is not None:
            offset = self.deform["offset"](self.deform["down"](feature_map))
            refined = self.deform["conv"](self.deform["down"](feature_map), offset)
            feature_map = feature_map + self.deform["up"](refined)

        # Selecting the pooling operator. The plain path delegates to timm's own
        # forward (identical numerics to the pretrained baseline).
        if self.pool_mode == "avg" and not self.spatial_attn and self.deform is None:
            pooled = self.net(images)
        else:
            pooled = self._pool_map(feature_map, images)

        parts = [pooled]
        if self.fpn_conv is not None and fpn_map is not None:
            parts.append(F.adaptive_avg_pool2d(self.fpn_conv(fpn_map), 1).flatten(1))
        if self.bilinear is not None:
            proj = self.bilinear[0](feature_map)                  # (B, d, h, w)
            proj = proj - proj.mean(dim=(2, 3), keepdim=True)
            gram = torch.einsum("bchw,bdhw->bcd", proj, proj)
            gram = gram.flatten(1) / float(proj.shape[-1] * proj.shape[-2])
            gram = torch.sign(gram) * torch.sqrt(gram.abs().clamp(min=1e-12))
            gram = F.normalize(gram, dim=1)
            parts.append(self.bilinear[2](self.bilinear[1](gram)))
        if self.freq is not None:
            parts.append(self.freq(self._freq_vector(images)))
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=1)

    def forward_map(self, images):
        """Return the raw feature map (B, C, h, w) instead of a pooled vector."""
        return self.net.forward_features(images)


class DinoBackbone(nn.Module):
    """DINOv2 ViT encoder producing one embedding per image.

    Uses the CLS token, optionally concatenated with the mean of the patch tokens
    (dense=True), which adds some spatial statistics for a fraction of the cost of
    the full token set.
    """

    def __init__(self, arch="dinov2_vits14", pretrained=True, dense=False, unfreeze_blocks=0):
        super().__init__()
        if arch not in DINOV2_WEIGHTS:
            raise ValueError("unknown dinov2 arch: %s" % arch)
        if DINOV2_REPO not in sys.path:
            sys.path.insert(0, DINOV2_REPO)
        from dinov2.hub.backbones import dinov2_vitb14, dinov2_vits14

        builder = {"dinov2_vits14": dinov2_vits14, "dinov2_vitb14": dinov2_vitb14}[arch]
        self.net = builder(pretrained=False)
        if pretrained:
            weights = DINOV2_WEIGHTS[arch]
            if not os.path.exists(weights):
                raise FileNotFoundError("dinov2 weights not found: %s" % weights)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.net.load_state_dict(state, strict=True)

        for param in self.net.parameters():
            param.requires_grad = False
        if unfreeze_blocks > 0:
            blocks = self.net.blocks
            for block in blocks[len(blocks) - unfreeze_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True
            for param in self.net.norm.parameters():
                param.requires_grad = True

        self.dense = dense
        self.feature_dim = self.net.embed_dim * (2 if dense else 1)

    def forward(self, images):
        tokens = self.net.forward_features(images)
        features = tokens["x_norm_clstoken"]
        if self.dense:
            features = torch.cat([features, tokens["x_norm_patchtokens"].mean(dim=1)], dim=-1)
        return features


def build_backbone(arch, pretrained, pool_stride=2, last_stride=2, dense=False, unfreeze_blocks=0,
                   drop_path_rate=0.0, trainable_stages=0, spatial_attn=False,
                   pool_mode="avg", gem_p=3.0, coverage_pool=False, grad_checkpoint=False,
                   mil_dim=64, norm="bn", freq_dim=0, bilinear_dim=0,
                   bilinear_out=64, fpn_dim=0, deform_refine=False,
                   pretrained_path=""):
    """ResNet18 (adjustable downsampling), DINOv2 ViT, or any timm model ("timm:<name>").

    pool_stride scales the stem's max-pool stride, which sets the overall output
    stride (2 -> 32, 4 -> 64). last_stride=1 keeps layer4 at stride 1, giving
    output stride 16. Both change how many pixels one final feature cell covers,
    i.e. the physical scale of the texture being summarised.
    """
    if arch.startswith("dinov2"):
        backbone = DinoBackbone(arch, pretrained, dense=dense, unfreeze_blocks=unfreeze_blocks)
        return backbone, backbone.feature_dim
    if arch.startswith("timm:"):
        name = arch.split(":", 1)[1]
        backbone = TimmBackbone(
            name, pretrained, unfreeze=unfreeze_blocks < 0,
            drop_path_rate=drop_path_rate, trainable_stages=trainable_stages,
            spatial_attn=spatial_attn, pool_mode=pool_mode, gem_p=gem_p,
            coverage_pool=coverage_pool, grad_checkpoint=grad_checkpoint, mil_dim=mil_dim,
            norm=norm, freq_dim=freq_dim, bilinear_dim=bilinear_dim,
            bilinear_out=bilinear_out, fpn_dim=fpn_dim,
            deform_refine=deform_refine, pretrained_path=pretrained_path,
        )
        return backbone, backbone.feature_dim
    if arch != "resnet18":
        raise ValueError("unsupported arch: %s" % arch)
    net = models.resnet18(pretrained=False)
    if pretrained:
        if not os.path.exists(CACHE_FILE):
            raise FileNotFoundError("pretrained weights not found at %s" % CACHE_FILE)
        net.load_state_dict(torch.load(CACHE_FILE, map_location="cpu"))
    feature_dim = net.fc.in_features
    net.fc = nn.Identity()
    if pool_mode == "gem":
        # replace the global average pool so the comparison is apples-to-apples
        net.avgpool = nn.Sequential(GeMPool(gem_p, coverage=False), nn.Flatten(1))
    if pool_stride != 2:
        net.maxpool.stride = pool_stride
        # kernel is 3x3, so padding must stay below 1.5
        net.maxpool.padding = 1
    if last_stride != 2:
        net.layer4[0].conv1.stride = (last_stride, last_stride)
        if last_stride == 1:
            net.layer4[0].conv2.stride = (1, 1)
        if net.layer4[0].downsample is not None:
            net.layer4[0].downsample[0].stride = (last_stride, last_stride)
    return net, feature_dim


class MultiViewRegressor(nn.Module):
    """Four views -> shared backbone -> attention pooling -> region LAI.

    Two heads:
      * main: region-level prediction from the attention-pooled feature
      * aux : per-view prediction (regularises the shared trunk via aux_weight)
    """

    def __init__(self, arch="resnet18", pretrained=True, n_views=4, dropout=0.2,
                 hidden_dim=256, attn_dim=128, aux_head=True, pool="attn",
                 gate_hidden=128,
                 multi_scale=False, small_scale=0.75, prior_dim=0,
                 prior_hidden=64, prior_out=32, pool_stride=2, last_stride=2,
                 dino_dense=False, unfreeze_blocks=0, n_bins=0,
                 drop_path_rate=0.0, trainable_stages=0, spatial_attn=False,
                 pool_mode="avg", gem_p=3.0, coverage_pool=False, grad_checkpoint=False,
                 mil_dim=64, norm="bn", freq_dim=0, bilinear_dim=0,
                 bilinear_out=64, fpn_dim=0, deform_refine=False,
                 pretrained_path="", var_head=False,
                 ct_enabled=False, ct_dim=128, ct_layers=1, ct_heads=4,
                 ct_grid=6, ct_pool="mean"):
        super().__init__()
        self.backbone, feature_dim = build_backbone(
            arch, pretrained, pool_stride, last_stride,
            dense=dino_dense, unfreeze_blocks=unfreeze_blocks,
            drop_path_rate=drop_path_rate, trainable_stages=trainable_stages,
            spatial_attn=spatial_attn, pool_mode=pool_mode, gem_p=gem_p,
            coverage_pool=coverage_pool, grad_checkpoint=grad_checkpoint, mil_dim=mil_dim,
            norm=norm, freq_dim=freq_dim, bilinear_dim=bilinear_dim,
            bilinear_out=bilinear_out, fpn_dim=fpn_dim,
            deform_refine=deform_refine, pretrained_path=pretrained_path,
        )
        # CNN + Transformer hybrid: the CNN supplies local texture, a small
        # Transformer re-models relations between spatial cells. Inactive by
        # default so all previous runs stay byte-identical.
        self.ct = None
        if ct_enabled:
            self.ct = CNNTransformerBranch(
                feature_dim, d_model=ct_dim, n_layers=ct_layers, n_heads=ct_heads,
                grid=ct_grid, dropout=dropout, pool=ct_pool,
            )
            feature_dim = self.ct.out_dim
        self.n_views = n_views
        self.aux_head_enabled = aux_head
        self.pool = pool
        # multi_scale: the same views are also fed at a smaller resolution (resized
        # from the *same* augmented crop, so both scales see identical content) and
        # the two feature sets are fused before the regression head.
        self.multi_scale = multi_scale
        self.small_scale = small_scale
        n_scale = 2 if multi_scale else 1
        feat_width = feature_dim * n_scale
        self.view_encoder = None
        self.view_pos = None
        self.view_norm = None
        self.static_w = None
        self.joint_gate = None
        if pool == "attn":
            self.attn = nn.Sequential(
                nn.Linear(feat_width, attn_dim),
                nn.Tanh(),
                nn.Linear(attn_dim, 1),
            )
            pooled_dim = feat_width
        elif pool == "static":
            # Ablation for the "fixed weight" family: ONE learnable weight per view,
            # shared by every sample. Trains exactly the same 4 numbers that the
            # attention gate would settle on, but cannot condition on the input at all.
            self.attn = None
            self.static_w = nn.Parameter(torch.zeros(n_views))
            pooled_dim = feat_width
        elif pool == "joint":
            # Joint gate: the scores come from ALL views concatenated, so the weight of
            # one view can depend on the content of the others ("if I1 is shadowed,
            # trade it for I3"). The plain attention gate scores each view
            # independently and structurally cannot express that.
            self.attn = None
            self.joint_gate = nn.Sequential(
                nn.Linear(feat_width * n_views, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, n_views),
            )
            pooled_dim = feat_width
        elif pool == "xattn":
            # Let the four views exchange information instead of just being
            # re-weighted: the views are four looks at the SAME quadrat, so a view
            # that is partly shadowed or blurred can be corrected by the others.
            self.attn = None
            layer = nn.TransformerEncoderLayer(
                d_model=feat_width, nhead=4, dim_feedforward=feat_width,
                dropout=dropout, activation="gelu",
            )
            self.view_encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.view_pos = nn.Parameter(torch.zeros(1, n_views, feat_width))
            nn.init.trunc_normal_(self.view_pos, std=0.02)
            self.view_norm = nn.LayerNorm(feat_width)
            pooled_dim = feat_width
        elif pool == "concat":
            self.attn = None
            pooled_dim = feat_width * n_views
        else:
            raise ValueError("unknown pool: %s" % pool)
        self.gate_hidden = gate_hidden
        self.prior_dim = prior_dim
        if prior_dim > 0:
            # side branch: hand-crafted canopy descriptors -> small embedding that is
            # concatenated with the CNN feature before the regression head
            self.prior_branch = nn.Sequential(
                nn.Linear(prior_dim, prior_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(prior_hidden, prior_out),
                nn.ReLU(inplace=True),
            )
            head_in = pooled_dim + prior_out
        else:
            self.prior_branch = None
            head_in = pooled_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.aux_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, 1)) if aux_head else None
        # Predictive uncertainty: a second output head predicting log-variance.
        # LAI labels are means of repeated SunScan readings, so each has its own
        # measurement variance; a calibrated regressor should report it.
        self.var_head = nn.Linear(head_in, 1) if var_head else None
        # optional auxiliary ordinal classifier: discretising LAI gives the trunk a
        # smoother, more strongly supervised signal than a single scalar target
        self.n_bins = int(n_bins)
        self.cls_head = nn.Linear(head_in, self.n_bins) if self.n_bins > 0 else None

    def _feature_map(self, images):
        """Feature map for the CNN+Transformer branch, for both backbone types."""
        backbone = self.backbone
        if hasattr(backbone, "forward_map"):
            return backbone.forward_map(images)
        # plain torchvision ResNet: run the layer stack manually, stop before pooling
        x = backbone.conv1(images)
        x = backbone.bn1(x)
        x = backbone.relu(x)
        x = backbone.maxpool(x)
        x = backbone.layer1(x)
        x = backbone.layer2(x)
        x = backbone.layer3(x)
        x = backbone.layer4(x)
        return x

    def forward(self, views, prior=None):
        # views: (batch, n_views, 3, H, W)
        batch, n_views = views.shape[0], views.shape[1]
        if self.ct is not None:
            flat_views = views.reshape(batch * n_views, *views.shape[2:])
            maps = self._feature_map(flat_views)
            feats = self.ct(maps).reshape(batch, n_views, -1)
        else:
            feats = self.backbone(views.reshape(batch * n_views, *views.shape[2:])).reshape(batch, n_views, -1)
        if self.multi_scale:
            flat_low = F.interpolate(
                views.reshape(batch * n_views, *views.shape[2:]),
                scale_factor=self.small_scale,
                mode="bilinear",
                align_corners=False,
                recompute_scale_factor=True,
            )
            feats_low = self.backbone(flat_low).reshape(batch, n_views, -1)
            fused = torch.cat([feats, feats_low], dim=-1)
        else:
            fused = feats
        if self.pool == "attn":
            weights = F.softmax(self.attn(fused).squeeze(-1), dim=1)
            pooled = torch.einsum("bv,bvf->bf", weights, fused)
        elif self.pool == "static":
            # same weights for every sample: broadcast the softmax of 4 scalars
            weights = F.softmax(self.static_w, dim=0).unsqueeze(0).expand(batch, n_views)
            pooled = torch.einsum("bv,bvf->bf", weights, fused)
        elif self.pool == "joint":
            logits = self.joint_gate(fused.reshape(batch, -1))
            weights = F.softmax(logits, dim=1)
            pooled = torch.einsum("bv,bvf->bf", weights, fused)
        elif self.pool == "xattn":
            tokens = self.view_norm(fused + self.view_pos)
            encoded = self.view_encoder(tokens.transpose(0, 1)).transpose(0, 1)
            pooled = encoded.mean(dim=1)
            # report the attention each view ends up with, for diagnostics
            weights = F.softmax((encoded * pooled.unsqueeze(1)).sum(-1), dim=1)
        else:
            weights = torch.full((batch, n_views), 1.0 / n_views, device=fused.device, dtype=fused.dtype)
            pooled = fused.reshape(batch, -1)
        if self.prior_branch is not None:
            if prior is None:
                raise ValueError("model was built with prior_dim>0 but no prior tensor was passed")
            pooled = torch.cat([pooled, self.prior_branch(prior)], dim=-1)
        main = self.head(pooled).squeeze(-1)
        aux = self.aux_head(feats).squeeze(-1) if self.aux_head is not None else None
        logits = self.cls_head(pooled) if self.cls_head is not None else None
        log_var = self.var_head(pooled).squeeze(-1) if self.var_head is not None else None
        return main, aux, weights, logits, log_var
