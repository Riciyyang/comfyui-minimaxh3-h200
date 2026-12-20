"""Standalone pure-PyTorch CodeFormer v0.1.0 face restoration (100% ModelScope weights, zero facexlib/HF downloads).

Aligns each detected face via ModelScope DWPose 5-point similarity warp to the canonical FFHQ 512x512 template,
runs CodeFormer with controllable fidelity weight `w` (default 0.72), and blends seamlessly back onto the frame.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.face_utils import FFHQ_512_TEMPLATE, MultiFaceDetector
from src.model_downloader import resolve_model_path


def _swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _normalize(in_channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


def _calc_mean_std(feat: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    size = feat.size()
    n, c = size[:2]
    feat_var = feat.view(n, c, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(n, c, 1, 1)
    feat_mean = feat.view(n, c, -1).mean(dim=2).view(n, c, 1, 1)
    return feat_mean, feat_std


def _adaptive_instance_normalization(content_feat: torch.Tensor, style_feat: torch.Tensor) -> torch.Tensor:
    size = content_feat.size()
    style_mean, style_std = _calc_mean_std(style_feat)
    content_mean, content_std = _calc_mean_std(content_feat)
    normalized_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized_feat * style_std.expand(size) + style_mean.expand(size)


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: Optional[int] = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.norm1 = _normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, self.out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = _normalize(self.out_channels)
        self.conv2 = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            self.conv_out = nn.Conv2d(in_channels, self.out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        x = x_in
        x = self.norm1(x)
        x = _swish(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = _swish(x)
        x = self.conv2(x)
        if self.in_channels != self.out_channels:
            x_in = self.conv_out(x_in)
        return x + x_in


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.norm = _normalize(in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_ = self.norm(x)
        q, k, v = self.q(h_), self.k(h_), self.v(h_)
        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w).permute(0, 2, 1)
        k = k.reshape(b, c, h * w)
        w_ = torch.bmm(q, k) * (int(c) ** (-0.5))
        w_ = F.softmax(w_, dim=2)
        v = v.reshape(b, c, h * w)
        w_ = w_.permute(0, 2, 1)
        h_ = torch.bmm(v, w_).reshape(b, c, h, w)
        return x + self.proj_out(h_)


class DownSample(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
        return self.conv(x)


class UpSample(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int = 1024, emb_dim: int = 256) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.emb_dim = emb_dim
        self.embedding = nn.Embedding(codebook_size, emb_dim)

    def get_codebook_feat(self, indices: torch.Tensor, shape: tuple[int, int, int, int]) -> torch.Tensor:
        indices = indices.view(-1, 1)
        min_encodings = torch.zeros(indices.shape[0], self.codebook_size, device=indices.device, dtype=self.embedding.weight.dtype)
        min_encodings.scatter_(1, indices, 1)
        z_q = torch.matmul(min_encodings, self.embedding.weight).view(shape)
        return z_q.permute(0, 3, 1, 2).contiguous()


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        nf: int = 64,
        emb_dim: int = 256,
        ch_mult: tuple[int, ...] = (1, 2, 2, 4, 4, 8),
        num_res_blocks: int = 2,
        resolution: int = 512,
        attn_resolutions: tuple[int, ...] = (16,),
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = [nn.Conv2d(in_channels, nf, kernel_size=3, stride=1, padding=1)]
        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        for i in range(len(ch_mult)):
            block_in = nf * in_ch_mult[i]
            block_out = nf * ch_mult[i]
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(block_in, block_out))
                block_in = block_out
                if curr_res in attn_resolutions:
                    blocks.append(AttnBlock(block_in))
            if i != len(ch_mult) - 1:
                blocks.append(DownSample(block_in))
                curr_res //= 2

        blocks.append(ResBlock(block_in, block_in))
        blocks.append(AttnBlock(block_in))
        blocks.append(ResBlock(block_in, block_in))
        blocks.append(_normalize(block_in))
        blocks.append(nn.Conv2d(block_in, emb_dim, kernel_size=3, stride=1, padding=1))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class Generator(nn.Module):
    def __init__(
        self,
        nf: int = 64,
        emb_dim: int = 256,
        ch_mult: tuple[int, ...] = (1, 2, 2, 4, 4, 8),
        res_blocks: int = 2,
        img_size: int = 512,
        attn_resolutions: tuple[int, ...] = (16,),
    ) -> None:
        super().__init__()
        ch_mult_rev = list(ch_mult)[::-1]
        block_in = nf * ch_mult_rev[0]
        curr_res = img_size // (2 ** (len(ch_mult_rev) - 1))

        blocks: list[nn.Module] = [
            nn.Conv2d(emb_dim, block_in, kernel_size=3, stride=1, padding=1),
            ResBlock(block_in, block_in),
            AttnBlock(block_in),
            ResBlock(block_in, block_in),
        ]
        for i in range(len(ch_mult_rev)):
            block_out = nf * ch_mult_rev[i]
            for _ in range(res_blocks):
                blocks.append(ResBlock(block_in, block_out))
                block_in = block_out
                if curr_res in attn_resolutions:
                    blocks.append(AttnBlock(block_in))
            if i != len(ch_mult_rev) - 1:
                blocks.append(UpSample(block_in))
                curr_res *= 2

        blocks.append(_normalize(block_in))
        blocks.append(nn.Conv2d(block_in, 3, kernel_size=3, stride=1, padding=1))
        self.blocks = nn.ModuleList(blocks)


class FuseSFTBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.encode_enc = ResBlock(2 * in_ch, out_ch)
        self.scale = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        )
        self.shift = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, enc_feat: torch.Tensor, dec_feat: torch.Tensor, w: float = 1.0) -> torch.Tensor:
        enc_feat = self.encode_enc(torch.cat([enc_feat, dec_feat], dim=1))
        scale = self.scale(enc_feat)
        shift = self.shift(enc_feat)
        residual = w * (dec_feat * scale + shift)
        return dec_feat + residual


class TransformerSALayer(nn.Module):
    def __init__(self, embed_dim: int = 512, nhead: int = 8, dim_mlp: int = 1024, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout)
        self.linear1 = nn.Linear(embed_dim, dim_mlp)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_mlp, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, tgt: torch.Tensor, query_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        tgt2 = self.norm1(tgt)
        q = k = tgt2 if query_pos is None else (tgt2 + query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(F.gelu(self.linear1(tgt2))))
        tgt = tgt + self.dropout2(tgt2)
        return tgt


class CodeFormerNet(nn.Module):
    """Exact sczhou/CodeFormer v0.1.0 architecture (strict state_dict compatible with codeformer.pth)."""

    def __init__(
        self,
        dim_embd: int = 512,
        n_head: int = 8,
        n_layers: int = 9,
        codebook_size: int = 1024,
        connect_list: tuple[str, ...] = ("32", "64", "128", "256"),
    ) -> None:
        super().__init__()
        self.connect_list = list(connect_list)
        self.encoder = Encoder(
            in_channels=3,
            nf=64,
            emb_dim=256,
            ch_mult=(1, 2, 2, 4, 4, 8),
            num_res_blocks=2,
            resolution=512,
            attn_resolutions=(16,),
        )
        self.quantize = VectorQuantizer(codebook_size=codebook_size, emb_dim=256)
        self.generator = Generator(
            nf=64,
            emb_dim=256,
            ch_mult=(1, 2, 2, 4, 4, 8),
            res_blocks=2,
            img_size=512,
            attn_resolutions=(16,),
        )
        self.position_emb = nn.Parameter(torch.zeros(256, dim_embd))
        self.feat_emb = nn.Linear(256, dim_embd)
        self.ft_layers = nn.Sequential(*[TransformerSALayer(embed_dim=dim_embd, nhead=n_head, dim_mlp=dim_embd * 2) for _ in range(n_layers)])
        self.idx_pred_layer = nn.Sequential(nn.LayerNorm(dim_embd), nn.Linear(dim_embd, codebook_size, bias=False))

        channels = {"16": 512, "32": 256, "64": 256, "128": 128, "256": 128, "512": 64}
        self.fuse_convs_dict = nn.ModuleDict({f_size: FuseSFTBlock(channels[f_size], channels[f_size]) for f_size in self.connect_list})

    def forward(self, x: torch.Tensor, w: float = 0.72, adain: bool = True) -> torch.Tensor:
        enc_feat_dict: dict[str, torch.Tensor] = {}
        # Exact official sczhou/CodeFormer fuse_encoder_block & fuse_generator_block indices
        fuse_encoder_block = {"512": 2, "256": 5, "128": 8, "64": 11, "32": 14, "16": 18}
        fuse_generator_block = {"16": 6, "32": 9, "64": 12, "128": 15, "256": 18, "512": 21}
        enc_out_list = {fuse_encoder_block[s] for s in self.connect_list}
        gen_fuse_list = {fuse_generator_block[s] for s in self.connect_list}

        for i, block in enumerate(self.encoder.blocks):
            x = block(x)
            if i in enc_out_list:
                enc_feat_dict[str(x.shape[-1])] = x.clone()

        lq_feat = x  # (B, 256, 16, 16)
        pos_emb = self.position_emb.unsqueeze(1).repeat(1, x.shape[0], 1)  # (256, B, 512)
        feat_emb = self.feat_emb(lq_feat.flatten(2).permute(2, 0, 1))  # (256, B, 512)
        query_emb = feat_emb
        for layer in self.ft_layers:
            query_emb = layer(query_emb, query_pos=pos_emb)

        logits = self.idx_pred_layer(query_emb).permute(1, 0, 2)  # (B, 256, 1024)
        soft_one_hot = F.softmax(logits, dim=2)
        _, top_idx = torch.topk(soft_one_hot, 1, dim=2)
        quant_feat = self.quantize.get_codebook_feat(top_idx, shape=(x.shape[0], 16, 16, 256))

        if adain:
            quant_feat = _adaptive_instance_normalization(quant_feat, lq_feat)

        x = quant_feat
        for i, block in enumerate(self.generator.blocks):
            x = block(x)
            if i in gen_fuse_list and w > 0.0:
                key = str(x.shape[-1])
                if key in self.fuse_convs_dict and key in enc_feat_dict:
                    x = self.fuse_convs_dict[key](enc_feat_dict[key].detach(), x, w=w)
        return x


def _build_68pt_face_mask_512(pts68: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Build an exact face-skin mask in aligned 512x512 space from the 68-pt jawline + brows (zero background halo!)."""
    ones = np.ones((pts68.shape[0], 1), dtype=np.float32)
    pts_hom = np.concatenate([pts68.astype(np.float32), ones], axis=1)
    pts_512 = (pts_hom @ M.T).astype(np.float32)

    # Jawline (0..16) + lifted forehead arc above eyebrows (17..26 shifted up by 22% of face height)
    jaw = pts_512[0:17]
    brows = pts_512[17:27].copy()
    face_h = max(40.0, float(pts_512[:, 1].max() - pts_512[:, 1].min()))
    brows[:, 1] -= face_h * 0.22
    hull_pts = np.concatenate([jaw, brows], axis=0)
    hull = cv2.convexHull(np.round(hull_pts).astype(np.int32))

    m = np.zeros((512, 512), dtype=np.float32)
    cv2.fillConvexPoly(m, hull, 1.0)
    # Slight erosion keeps mask strictly inside facial skin so hair & background never get a halo
    m = cv2.erode(m, np.ones((9, 9), np.uint8), iterations=1)
    m = cv2.GaussianBlur(m, (31, 31), 0)
    return np.clip(m, 0.0, 1.0)


class CodeFormerRestorer:
    """High-fidelity CUDA CodeFormer face restorer driven by ModelScope DWPose 5-point landmarks."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = resolve_model_path("codeformer_v0_1_0", require_exists=True)
        self.detector = MultiFaceDetector()

        net = CodeFormerNet()
        ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=True)
        sd = ckpt.get("params_ema", ckpt)
        net.load_state_dict(sd, strict=True)
        self.net = net.to(self.device).eval()

    def restore_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        fidelity_w: float = 0.65,
        blend_strength: float = 0.85,
        min_face_px: int = 52,
    ) -> tuple[np.ndarray, int]:
        """Detect & restore frontal/3-4 faces in a BGR frame (typically 1920x1080). Returns (restored_bgr, faces_count)."""
        h, w = frame_bgr.shape[:2]
        faces = self.detector.detect(frame_bgr, min_face_px=min_face_px, max_faces=4)
        if not faces:
            return frame_bgr, 0

        out = frame_bgr.copy()
        restored_count = 0
        for face in faces:
            pts5 = face["pts5"]
            # Skip extreme side-profiles where FFHQ frontal 5-pt alignment would squash & hallucinate frontal features
            eye_dx = float(abs(pts5[1, 0] - pts5[0, 0]))
            eye_y = float((pts5[0, 1] + pts5[1, 1]) * 0.5)
            mouth_y = float((pts5[3, 1] + pts5[4, 1]) * 0.5)
            eye_to_mouth = max(1.0, abs(mouth_y - eye_y))
            if (eye_dx / eye_to_mouth) < 0.62:
                continue

            M, _ = cv2.estimateAffinePartial2D(pts5, FFHQ_512_TEMPLATE, method=cv2.LMEDS)
            if M is None:
                continue

            aligned_bgr = cv2.warpAffine(
                frame_bgr, M, (512, 512), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101
            )
            rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ten = torch.from_numpy((rgb - 0.5) / 0.5).permute(2, 0, 1).unsqueeze(0).to(self.device)

            # Adaptive fidelity: stronger restoration (w~0.52) on small/medium distorted faces; high fidelity (0.82) on large closeups
            is_large_closeup = face["height_ratio"] >= 0.36
            eff_w = max(fidelity_w, 0.82) if is_large_closeup else min(fidelity_w, 0.52)
            eff_blend = min(blend_strength, 0.65) if is_large_closeup else blend_strength

            with torch.no_grad():
                pred = self.net(ten, w=eff_w, adain=True)
            out_rgb = ((pred.squeeze(0).permute(1, 2, 0).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().cpu().numpy().astype(np.uint8)
            restored_512 = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

            face_mask_512 = _build_68pt_face_mask_512(face["pts68"], M)
            # Mild LAB luminance/chroma match inside exact face hull so lighting matches cinema grade seamlessly
            s_lab = cv2.cvtColor(restored_512, cv2.COLOR_BGR2LAB).astype(np.float32)
            r_lab = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            sel = face_mask_512 > 0.35
            if int(sel.sum()) >= 64:
                for c in range(3):
                    sm, ss = float(s_lab[:, :, c][sel].mean()), max(float(s_lab[:, :, c][sel].std()), 1.0)
                    rm, rs = float(r_lab[:, :, c][sel].mean()), max(float(r_lab[:, :, c][sel].std()), 1.0)
                    sc = min(1.12, max(0.88, rs / ss))
                    s_lab[:, :, c] = (s_lab[:, :, c] - sm) * sc + rm
                restored_512 = cv2.cvtColor(np.clip(s_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

            inv_M = cv2.invertAffineTransform(M)
            warped_face = cv2.warpAffine(
                restored_512, inv_M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT
            )
            warped_mask = cv2.warpAffine(
                face_mask_512, inv_M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
            m3 = np.clip(warped_mask * eff_blend, 0.0, 1.0)[..., None]
            out = np.clip(out.astype(np.float32) * (1.0 - m3) + warped_face.astype(np.float32) * m3, 0, 255).astype(np.uint8)
            restored_count += 1

        return out, restored_count

    def close(self) -> None:
        del self.net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
