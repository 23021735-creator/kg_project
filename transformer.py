"""Transformer Encoder-Decoder tu cai dat (Vaswani et al., 2017). Khong dung nn.Transformer."""
import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        assert d_model % heads == 0
        self.h, self.d = heads, d_model // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, query, key, value, mask):
        """mask: bool, True = duoc phep nhin, broadcast duoc voi (B, h, Lq, Lk)."""
        b = query.size(0)
        q, k, v = (lin(x).view(b, -1, self.h, self.d).transpose(1, 2)
                   for lin, x in ((self.q, query), (self.k, key), (self.v, value)))
        # Scaled dot-product attention
        score = q @ k.transpose(-2, -1) / math.sqrt(self.d)
        score = score.masked_fill(~mask, torch.finfo(score.dtype).min)
        attn = self.drop(score.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, -1, self.h * self.d)
        return self.o(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class Residual(nn.Module):
    """LayerNorm(x + Dropout(sublayer(x))) nhu bai bao goc (post-norm)."""

    def __init__(self, d_model, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.drop(sublayer(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.attn, self.ff = MultiHeadAttention(d, h, p), FeedForward(d, d_ff, p)
        self.r1, self.r2 = Residual(d, p), Residual(d, p)

    def forward(self, x, src_mask):
        x = self.r1(x, lambda y: self.attn(y, y, y, src_mask))
        return self.r2(x, self.ff)


class DecoderLayer(nn.Module):
    def __init__(self, d, h, d_ff, p):
        super().__init__()
        self.self_attn = MultiHeadAttention(d, h, p)
        self.cross_attn = MultiHeadAttention(d, h, p)
        self.ff = FeedForward(d, d_ff, p)
        self.r1, self.r2, self.r3 = (Residual(d, p) for _ in range(3))

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.r1(x, lambda y: self.self_attn(y, y, y, tgt_mask))
        x = self.r2(x, lambda y: self.cross_attn(y, memory, memory, src_mask))
        return self.r3(x, self.ff)


def positional_encoding(length, d_model):
    pos = torch.arange(length).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe = torch.zeros(length, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Transformer(nn.Module):
    def __init__(self, vocab, pad_id=0, d_model=512, heads=8, d_ff=2048,
                 layers=6, dropout=0.1, max_len=512):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.embed = nn.Embedding(vocab, d_model)  # dung chung cho input, output
        self.register_buffer("pe", positional_encoding(max_len, d_model), persistent=False)
        self.drop = nn.Dropout(dropout)
        args = (d_model, heads, d_ff, dropout)
        self.encoder = nn.ModuleList(EncoderLayer(*args) for _ in range(layers))
        self.decoder = nn.ModuleList(DecoderLayer(*args) for _ in range(layers))
        self.out = nn.Linear(d_model, vocab, bias=False)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.embed.weight, 0, d_model ** -0.5)
        self.out.weight = self.embed.weight  # weight tying

    def _embed(self, ids):
        x = self.embed(ids) * math.sqrt(self.d_model)
        return self.drop(x + self.pe[:ids.size(1)])

    def src_mask(self, src):
        return (src != self.pad_id)[:, None, None, :]

    def tgt_mask(self, tgt):
        n = tgt.size(1)
        causal = torch.ones(n, n, dtype=torch.bool, device=tgt.device).tril()
        return (tgt != self.pad_id)[:, None, None, :] & causal

    def encode(self, src):
        x, mask = self._embed(src), self.src_mask(src)
        for layer in self.encoder:
            x = layer(x, mask)
        return x

    def decode(self, tgt, memory, src):
        x, s_mask, t_mask = self._embed(tgt), self.src_mask(src), self.tgt_mask(tgt)
        for layer in self.decoder:
            x = layer(x, memory, s_mask, t_mask)
        return x

    def forward(self, src, tgt):
        return self.out(self.decode(tgt, self.encode(src), src))

    @torch.no_grad()
    def greedy(self, src, bos, eos, max_new):
        """Sinh tu hoi quy."""
        memory = self.encode(src)
        ys = torch.full((src.size(0), 1), bos, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_new):
            nxt = self.out(self.decode(ys, memory, src)[:, -1]).argmax(-1)
            nxt = nxt.masked_fill(done, self.pad_id)
            ys = torch.cat([ys, nxt[:, None]], dim=1)
            done |= nxt == eos
            if done.all():
                break
        return ys[:, 1:]
