"""A padded-batch form of `experiments/advisor/framenet.py`'s FrameNet: PolicyValueNet's run-mode forward
(supporting both v32260/v3 and V4 `xmem_attn + typed_stem + shared_id_emb + unified_cand + public_value_head`)
over B frames at once, with no data-dependent shapes or host syncs (so a batch is one stream of kernel launches,
and can be captured & replayed as a single CUDA graph per `(B, S, C)` bucket).

Inputs, padded to S tokens and C candidates per frame:
  header [B,34] long, tok_ints [B,S,5] long, tok_feats [B,S,22] f32 (raw), tok_priv [B,S,2] f32, n_tok [B] long,
  cand_ints [B,C,5] long, cand_feats [B,C,14] f32 (raw),
  optional cand_ok [B,C] bool (valid & non-deduped representative candidates),
  optional cand_mult [B,C] f32 (dedup equivalence-class multiplicity, >= 1.0).
Outputs: logits [B,C] (masked to -inf on invalid/deduped slots), value [B], aux [B,2], fh [B,C,5].

Each frame's result matches `PolicyValueNet.forward_infer` (and FrameNet / ONNX for legacy models):
  - Padded tokens are masked out of every cross-token sum, self-attention, and owner/pool one-hots.
  - For V4 `xmem_attn`, memory keys live directly at static shape `[B, 1 + S, d]` (`[xm_null, m_0..m_{S-1}]`)
    masked by `is_mem`, which is mathematically identical to packed/scattered `[B, 1 + W, d]` with zero host syncs.
  - For `unified_cand`, candidates are appended at static shape `[B, S + N_POOLS + C, d]` masked by `cand_ok`.
"""
from __future__ import annotations

import copy
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from sts2env.protocol import TokenKind as TK, Zone, DecisionKind as DK
from sts2rl import model as M
from sts2rl.features import N_POOLS


def squash(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log(1.0 + torch.clamp(torch.abs(x), max=1e4))


class BatchFrameNet(nn.Module):
    def __init__(self, net: M.PolicyValueNet, stage_b=None, *, bf16=False):
        super().__init__()
        cfg = net.cfg
        assert not (cfg.macro_attend or cfg.oracle or cfg.recycle or getattr(cfg, "obs_v29", False)), "unsupported config"
        assert cfg.obs_v16 and cfg.obs_v17 and cfg.obs_v18 and cfg.obs_v19, "expects obs_v16..v19"
        assert not getattr(cfg, "cand_attn_cross", False), "cand_attn_cross not supported in BatchFrameNet"
        assert getattr(cfg, "loop_layers", 1) <= 1, "loop_layers > 1 not supported in BatchFrameNet"
        self.net = net
        self.cfg = cfg
        self.encoder_bf16 = bf16
        self.shared_id_emb = bool(getattr(cfg, "shared_id_emb", False))
        self.typed_stem = bool(getattr(cfg, "typed_stem", False))
        self.xmem_attn = bool(getattr(cfg, "xmem_attn", False))
        self.unified_cand = bool(getattr(cfg, "unified_cand", False))
        self.public_value_head = bool(getattr(cfg, "public_value_head", False))
        self.cand_attn = bool(getattr(cfg, "cand_attn", False))
        self.cand_edge_bias = bool(getattr(cfg, "cand_edge_bias", False))
        self.cand_zero_sum = bool(getattr(cfg, "cand_zero_sum", False))
        with torch.no_grad():
            self.register_buffer("content", net.content_proj(net.content_table.to(net.content_proj.weight.dtype)).detach().clone())
        self.hl_beta_zero = (not cfg.value_hl) or float(net.hl_beta) == 0.0
        # constants as buffers: no host-to-device copy inside the forward (a CUDA graph cannot hold one)
        self.register_buffer("shop_scale", torch.tensor([5.0, 300.0]))
        self.register_buffer("v18_scale", torch.tensor([3.0, 10.0]))
        self.register_buffer("pool_ids", torch.arange(N_POOLS))

        self.value_layers = None
        if stage_b is not None:
            if len(net.encoder.layers) != 6 or not self.hl_beta_zero:
                raise ValueError("Stage B requires six layers and an inactive HL value head")
            if not torch.equal(stage_b["mode"].cpu(), net.mode_emb.weight[1].detach().cpu()):
                raise ValueError("Stage B mode embedding disagrees with base checkpoint")
            self.value_layers = copy.deepcopy(net.encoder.layers[4:])
            self.norm_v = copy.deepcopy(net.norm)
            self.value_head = copy.deepcopy(net.value_mlp)
            remaining = dict(stage_b)
            del remaining["mode"]
            for idx, layer in enumerate(self.value_layers, 4):
                state = {}
                for key in layer.state_dict():
                    src = key.removeprefix("self_attn.").replace("in_proj_", "in_proj.")
                    state[key] = remaining.pop(f"layers.{idx}.{src}")
                layer.load_state_dict(state)
            for module, prefix in ((self.norm_v, "norm"), (self.value_head, "value_mlp")):
                module.load_state_dict({k: remaining.pop(f"{prefix}.{k}") for k in module.state_dict()})
            if remaining:
                raise ValueError(f"unexpected Stage B keys: {sorted(remaining)}")

    @staticmethod
    def _emb(table: nn.Embedding, idx: torch.Tensor) -> torch.Tensor:
        return F.embedding(idx.clamp(0, table.num_embeddings - 1), table.weight)

    def _vemb(self, role: str, idx: torch.Tensor) -> torch.Tensor:
        net, cfg = self.net, self.cfg
        if not self.shared_id_emb:
            return self._emb(getattr(net, role), idx)
        i = idx.clamp(0, cfg.vocab_size - 1)
        sr = cfg.shared_id_rows
        i = torch.where(i < sr, i, torch.full_like(i, M.UNK_ID))
        return F.embedding(i, net.sid_emb.weight) * net.sid_gain[M.ID_ROLES.index(role)]

    def _vemb_f(self, role: str, x: torch.Tensor) -> torch.Tensor:
        idx = torch.round(torch.clamp(x, 0.0, float(self.cfg.vocab_size - 1))).to(torch.long)
        return self._vemb(role, idx)

    @staticmethod
    def _emb_f(table: nn.Embedding, x: torch.Tensor) -> torch.Tensor:
        idx = torch.round(torch.clamp(x, 0.0, float(table.num_embeddings - 1))).to(torch.long)
        return F.embedding(idx, table.weight)

    def _typed_stem_flat(self, tf_flat: torch.Tensor, fk: torch.Tensor) -> torch.Tensor:
        """Exact padded-batch match to `PolicyValueNet._typed_stem` (zero host syncs)."""
        net = self.net
        x = tf_flat[:, :M.STEM_F] if tf_flat.shape[1] >= M.STEM_F else F.pad(tf_flat, (0, M.STEM_F - tf_flat.shape[1]))
        sub = torch.round(torch.expm1(x[:, 0].float().clamp(0.0, 2.0))).long().clamp(0, 4)
        cstat = fk == int(TK.COMBAT_STAT)
        t = torch.where(cstat, 16 + sub, fk.clamp(0, 15))
        oh = F.one_hot(t, M.STEM_TYPES).to(x.dtype)
        h = net.ts_out(F.silu(net.ts_in((oh[:, :, None] * x[:, None, :]).reshape(x.shape[0], -1))))
        cre = fk == int(TK.CREATURE)
        player = x[:, 5] > 0.3
        grp = torch.where(
            cre & player,
            0,
            torch.where(
                cre,
                1,
                torch.where(
                    (fk == int(TK.CARD)) | (fk == int(TK.SELECTED_CARD)),
                    2,
                    torch.where(fk == int(TK.GLOBAL), 3, torch.where(cstat, 4, -1)),
                ),
            ),
        )
        go = F.one_hot(grp.clamp(min=0), len(M.PLE_TOK_COLS)).to(x.dtype) * (grp >= 0).to(x.dtype)[:, None]
        cols = net.ple_tok_cols[grp.clamp(min=0)]
        p = net._ple(torch.gather(x, 1, cols)).to(x.dtype)
        return (h + net.ts_ple((go[:, :, None] * p[:, None, :]).reshape(x.shape[0], -1))).to(x.dtype)

    def _cand_stem_flat(self, fcf: torch.Tensor, mac_flat: torch.Tensor) -> torch.Tensor:
        """Exact padded-batch match to `PolicyValueNet._cand_stem` (zero host syncs)."""
        net = self.net
        n = max(max(c) for c in M.PLE_CAND_COLS) + 1
        x = fcf if fcf.shape[1] >= n else F.pad(fcf, (0, n - fcf.shape[1]))
        mac = mac_flat.long()
        p = net._ple(torch.gather(x, 1, net.ple_cand_cols[mac])).to(x.dtype)
        go = F.one_hot(mac, 2).to(x.dtype)
        return net.ts_cple((go[:, :, None] * p[:, None, :]).reshape(x.shape[0], -1))

    def _xmem_keys(
        self,
        e: torch.Tensor,
        kind: torch.Tensor,
        owner: torch.Tensor,
        aux: torch.Tensor,
        tok_feats_raw: torch.Tensor,
        n_tok: torch.Tensor,
        valid: torch.Tensor,
        role: torch.Tensor,
    ):
        """Static-shape `[B, 1 + S, d]` V4-A cross-attention memory matching `features._mem_meta` + `model._xmem_kv`."""
        net = self.net
        B, S, d = e.shape
        dev = e.device
        is_mem = valid & ((role >= 0) | (role == -2) | (role == -3))
        mrole = torch.where(
            role >= 0,
            role,
            torch.where(kind == int(TK.COMBAT_STAT), 6, torch.where(kind == int(TK.MOVE), 7, 5)),
        )
        ok = (owner >= 0) & (owner < n_tok[:, None]) & valid
        own0 = torch.where(ok, owner, torch.zeros_like(owner))
        bi = torch.arange(B, device=dev)[:, None]
        ok_kind = torch.where(ok, kind[bi, own0], torch.full_like(kind, -1))
        is_player = tok_feats_raw[bi, own0, 5] > 0.5
        slot = aux[bi, own0].clamp(0, 7)
        mowner = torch.where(
            ~ok,
            0,
            torch.where(
                ok_kind == int(TK.CREATURE),
                torch.where(is_player, 1, 2 + slot),
                torch.where((ok_kind == int(TK.CARD)) | (ok_kind == int(TK.SELECTED_CARD)), 10, 11),
            ),
        )
        f0 = torch.round(tok_feats_raw[..., 0]).to(torch.long)
        msub = torch.where(
            kind == int(TK.MOVE),
            f0.clamp(0, 3),
            torch.where(kind == int(TK.COMBAT_STAT), 4 + f0.clamp(0, 4), 9),
        )
        m = (
            e
            + F.embedding(mrole.clamp(0, M.XM_ROLES - 1), net.xm_role.weight).to(e.dtype)
            + F.embedding(mowner.clamp(0, M.XM_OWNERS - 1), net.xm_owner.weight).to(e.dtype)
            + F.embedding(msub.clamp(0, M.XM_SUBS - 1), net.xm_sub.weight).to(e.dtype)
        )
        m = net.xm_norm(m).to(e.dtype)
        keys = torch.cat([net.xm_null.to(e.dtype).expand(B, 1, d), m], 1)  # [B, 1 + S, d]
        xm_ok = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), is_mem], 1)  # [B, 1 + S]
        return keys, xm_ok

    def _attend(self, x: torch.Tensor, key_ok: torch.Tensor, layers, xm=None) -> torch.Tensor:
        """The encoder stack over x [B, L, d]; keys with key_ok [B, L] False are masked.
        When V4 `xmem_attn` is active (`xm = (keys, xm_ok)`), projects shared `(xk, xv)` once and runs
        interleaved `xm_read[j]` after each layer `i` in `net._xm_slot` using CUDA-graph-safe SDPA."""
        net = self.net
        B, L, d = x.shape
        H = self.cfg.heads
        dh = d // H
        bias = torch.where(key_ok, torch.zeros_like(key_ok, dtype=x.dtype), torch.full_like(key_ok, float("-inf"), dtype=x.dtype))[:, None, None, :]
        xk = xv = xbias = None
        if xm is not None:
            keys, xm_ok = xm
            kv = net.xm_kv(keys).view(B, keys.shape[1], 2, H, dh)
            xk, xv = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
            xbias = torch.where(
                xm_ok,
                torch.zeros_like(xm_ok, dtype=xk.dtype),
                torch.full_like(xm_ok, float("-inf"), dtype=xk.dtype),
            )[:, None, None, :]
        xm_slot = getattr(net, "_xm_slot", {}) if xm is not None else {}
        for i, layer in enumerate(layers):
            h = layer.norm1(x)
            qkv = F.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
            q = q.reshape(B, L, H, dh).transpose(1, 2)
            k = k.reshape(B, L, H, dh).transpose(1, 2)
            v = v.reshape(B, L, H, dh).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            o = o.transpose(1, 2).reshape(B, L, d)
            x = x + layer.self_attn.out_proj(o)
            x = x + layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
            j = xm_slot.get(i)
            if j is not None:
                x = x + net.xm_read[j](x, xk, xv, xbias).to(x.dtype)
        return x

    def forward(
        self,
        header,
        tok_ints,
        tok_feats_raw,
        tok_priv,
        n_tok,
        cand_ints,
        cand_feats_raw,
        cand_ok=None,
        cand_mult=None,
    ):
        net, cfg = self.net, self.cfg
        vs = cfg.vocab_size
        B, S = tok_ints.shape[:2]
        C = cand_ints.shape[1]
        dev = tok_ints.device
        kind, ids, zone, owner, aux = (tok_ints[..., j] for j in range(5))  # [B, S]
        ar = torch.arange(S, device=dev)
        valid = ar[None, :] < n_tok[:, None]  # [B, S]
        if cand_ok is None:
            cand_ok = torch.ones((B, C), dtype=torch.bool, device=dev)
        tfa = squash(tok_feats_raw)
        cf = squash(cand_feats_raw)
        dec = header[:, 1]
        in_combat = header[:, 11]
        is_macro = (in_combat == 0) & (dec != int(DK.COMBAT)) & (dec != int(DK.GAME_OVER)) & (dec != int(DK.STUCK))  # [B]

        card = kind == int(TK.CARD)
        role = torch.full_like(kind, -1)
        for z, slot in ((int(Zone.DRAW), 0), (int(Zone.DISCARD), 1), (int(Zone.EXHAUST), 2), (int(Zone.DECK), 3)):
            role = torch.where(card & (zone == z), torch.full_like(role, slot), role)
        role = torch.where((kind == int(TK.RELIC)) & (zone == int(Zone.ALLY)), torch.full_like(role, 4), role)
        role = torch.where((kind == int(TK.POWER)) | (kind == int(TK.COMBAT_STAT)), torch.full_like(role, -2), role)
        role = torch.where(kind == int(TK.MOVE), torch.full_like(role, -3), role)
        role = torch.where(kind == int(TK.ENCOUNTER_POOL), torch.full_like(role, -4), role)
        role = torch.where(kind == int(TK.FUTURE_CONTENT), torch.full_like(role, -5), role)
        role = torch.where(kind == int(TK.ORACLE), torch.full_like(role, -6), role)
        role = torch.where(valid, role, torch.full_like(role, -99))  # padding: no role at all
        core = role == -1

        # ---- token embeddings: token-local, over the flattened [B*S] tokens ----
        fk = kind.reshape(-1)
        tf_all = tfa.reshape(B * S, -1)
        raw = tok_feats_raw.reshape(B * S, -1)
        tf, tf27 = tf_all[:, :20], tf_all[:, 20:22]
        tf, tf15 = M._split_v15(tf, fk)
        tf, tf16 = M._split_v16(tf, fk)
        tf, tf17 = M._split_v17(tf, fk)
        tf, tf18 = M._split_v18(tf, fk)
        tf, tf19 = M._split_v19(tf, fk)
        tf, tf14 = M._split_v14(tf, fk)
        tf, tf13 = M._split_v13(tf, fk)
        tf, tf_new = M._split_v11(tf, fk)
        fids, faux = ids.reshape(-1), aux.reshape(-1)
        kemb = self._emb(net.kind_emb, fk)
        e = (
            self._vemb("id_emb", fids)
            + self._vemb("aux_emb", faux)
            + kemb
            + self._emb(net.zone_emb, zone.reshape(-1))
            + net.feat(tf[:, :16])
            + net._feat_tail(tf, fk)
            + (F.embedding(fids.clamp(0, vs - 1), self.content) + F.embedding(faux.clamp(0, vs - 1), self.content)).to(tf.dtype)
        )
        v11 = net.feat_v11(tf_new).to(e.dtype)
        e = torch.where((fk == int(TK.COMBAT_STAT))[:, None], v11 + kemb.to(e.dtype), e + v11)
        e = e + net.feat_v13(tf13).to(e.dtype) + net.feat_v14(tf14).to(e.dtype) + net.feat_v15(tf15).to(e.dtype)
        e = e + net.feat_v16(tf16[:, 12:15]).to(e.dtype)
        gain = ((fk == int(TK.OPTION)) & (raw[:, 15] > 0)).to(e.dtype)[:, None]
        e = e + gain * (self._vemb_f("aux_emb", raw[:, 15]) * net.gain_gate).to(e.dtype)
        e = e + net.pw_order(tf17[:, 7:8]).to(e.dtype)
        e = e + net.map_v18(tf18[:, 16:19]).to(e.dtype)
        e = e + net.feat_v19(torch.cat([tf19[:, 8:12], tf19[:, 16:20]], -1)).to(e.dtype)
        if cfg.obs_v27:
            e = e + net.feat_v27(tf27).to(e.dtype)
        if self.typed_stem:
            e = e + self._typed_stem_flat(tf_all, fk).to(e.dtype)
        d = e.shape[1]
        e = e.reshape(B, S, d)

        # ---- global record (header-derived, per frame) ----
        h = header
        hf = h.to(torch.float32)
        gb = h[:, 16:18].clamp(0, vs - 1)
        gl = h[:, 21:23].clamp(0, vs - 1)
        hist = squash(hf[:, 18:21])
        stage = hf[:, 24:26]
        fmt = h[:, 0]
        old16 = fmt < 16
        can = torch.where(old16, torch.ones_like(hf[:, 26]), hf[:, 26])
        n_hand = (card & (zone == int(Zone.HAND)) & valid).to(torch.float32).sum(1)
        space = torch.where(old16, torch.clamp(10.0 - n_hand, min=0.0), hf[:, 27]) * (in_combat > 0).to(torch.float32)
        draw_f = torch.stack([can, space / 10.0], -1)
        zero2 = torch.zeros_like(hf[:, 28:30])
        shop_f = torch.where((fmt >= 17)[:, None], hf[:, 28:30] / self.shop_scale, zero2)
        v18_f = torch.where((fmt >= 18)[:, None], hf[:, 30:32] / self.v18_scale, zero2)
        v19_f = torch.where((fmt >= 19)[:, None], hf[:, 32:34] / 10.0, zero2)
        gvec = (
            self._vemb("boss_emb", gb).sum(1)
            + self._vemb("boss2_emb", gb[:, 1])
            + net.hist_lin(hist)
            + self._vemb("hist_n_emb", gl[:, 0])
            + self._vemb("hist_e_emb", gl[:, 1])
            + net.stage_lin(stage)
            + net.draw_lin(draw_f)
            + net.shop_lin(shop_f)
            + net.v18_lin(v18_f)
            + net.v19_lin(v19_f)
        )  # [B, d]
        is_glob = ((kind == int(TK.GLOBAL)) & valid).to(e.dtype)[..., None]  # [B, S, 1]
        enc = (role == -4).to(e.dtype)[..., None]
        encv = (
            self._vemb("enc_next", ids) * tfa[..., 5:6]
            + self._vemb("enc_bag", ids) * tfa[..., 4:5]
            + self._vemb("enc_seen", ids) * tfa[..., 3:4]
        )
        enc_sum = (enc * encv).sum(1)  # [B, d]
        has_glob = is_glob.sum((1, 2)) > 0
        e = e + is_glob * (gvec + torch.where(has_glob[:, None], enc_sum, torch.zeros_like(enc_sum))).to(e.dtype)[:, None, :]

        # ---- V4-A cross-attention memory (built BEFORE powers/moves are added to owners) ----
        xm = self._xmem_keys(e, kind, owner, aux, tok_feats_raw, n_tok, valid, role) if self.xmem_attn else None

        # ---- powers -> owner creature, move previews -> owner monster ----
        valid_owner = (owner >= 0) & (owner < n_tok[:, None]) & valid
        own_oh = ((owner[..., None] == ar[None, None, :]) & valid_owner[..., None]).to(e.dtype)  # [B, S(src), S(dst)]
        mv = net.move_out(F.gelu(net.move_in(e))).to(e.dtype)
        pw = e + net.bind_pw_out(F.gelu(net.bind_pw_in(e))).to(e.dtype)
        ret = (kind == int(TK.POWER)) & (tfa[..., 19] > 0)
        pw = torch.where(ret[..., None], pw * net.ret_gate.to(pw.dtype), pw)
        bridge = (kind == int(TK.POWER)) & (tfa[..., 18] > 0)
        pw = torch.where(bridge[..., None], pw * net.bridge_gate.to(pw.dtype), pw)
        locked = (kind == int(TK.POWER)) & (tfa[..., 17] > 0)
        pw = torch.where(locked[..., None], pw * net.shop_gate.to(pw.dtype), pw)
        is_pw = (role == -2).to(e.dtype)[..., None]
        is_mv = (role == -3).to(e.dtype)[..., None]
        ot = own_oh.transpose(1, 2)
        e = e + ot @ (pw * is_pw) + ot @ (mv * is_mv)

        # ---- pool slots ----
        pool_oh = (role[..., None] == self.pool_ids[None, None, :]).to(e.dtype)  # [B, S, 5]
        pt = e + net.bind_pool_out(F.gelu(net.bind_pool_in(e))).to(e.dtype)
        sums = pool_oh.transpose(1, 2) @ pt  # [B, 5, d]
        cnt = pool_oh.sum(1)  # [B, 5]
        pools = (
            sums / torch.clamp(cnt, min=1.0)[..., None]
            + net.pool_emb.to(sums.dtype)
            + (torch.log(1.0 + cnt)[..., None] * net.pool_n).to(sums.dtype)
        )

        # ---- candidate action embeddings (computed pre-encoder for unified_cand) ----
        ci = cand_ints
        bi = torch.arange(B, device=dev)[:, None]
        fci = ci.reshape(B * C, -1)
        fcf = cf.reshape(B * C, -1)
        act_flat = (
            self._emb(net.act_emb, fci[:, 0])
            + self._vemb("cand_id_emb", fci[:, 3])
            + net.cand_feat(fcf[:, :4])
            + net._cand_tail(fcf[:, 4:8], fci[:, 0])
            + net.cand_v19(fcf[:, 8:12])
        )
        if cfg.obs_v26:
            act_flat = act_flat + net.cand_v26(fcf[:, 12:14])
        if self.typed_stem:
            mac_flat = is_macro[:, None].expand(B, C).reshape(B * C)
            act_flat = act_flat + self._cand_stem_flat(fcf, mac_flat).to(act_flat.dtype)
        act = act_flat.reshape(B, C, d)

        def ref_pre(col):
            a = ci[..., col]
            ok = (a >= 0) & (a < n_tok[:, None])
            a0 = torch.where(ok, a, torch.zeros_like(a))
            return torch.where(ok[..., None], e[bi, a0], net.none_ref.to(e.dtype).expand(B, C, -1))

        # ---- attention over core tokens + pool slots (+ candidates when unified_cand) ----
        if self.unified_cand:
            ha_pre, hb_pre = ref_pre(1), ref_pre(2)
            u_cand = net.uc_in(torch.cat([ha_pre, hb_pre, act.to(e.dtype)], -1)) + net.uc_type_emb.to(e.dtype)
            if cand_mult is not None:
                u_cand = u_cand + torch.log(cand_mult.clamp(min=1.0)).to(u_cand.dtype)[..., None] * net.uc_mult_emb.to(u_cand.dtype)
            x = torch.cat([e, pools.to(e.dtype), u_cand.to(e.dtype)], 1)
            key_ok = torch.cat([core, torch.ones((B, N_POOLS), dtype=torch.bool, device=dev), cand_ok], 1)
        else:
            x = torch.cat([e, pools.to(e.dtype)], 1)
            key_ok = torch.cat([core, torch.ones((B, N_POOLS), dtype=torch.bool, device=dev)], 1)

        layers = net.encoder.layers
        precision = torch.autocast(x.device.type, dtype=torch.bfloat16) if self.encoder_bf16 else nullcontext()
        with precision:
            if self.value_layers is None:
                hx = net.norm(self._attend(x, key_ok, layers, xm=xm))
            else:
                shared = self._attend(x, key_ok, (layers[i] for i in range(4)), xm=xm)
                hx = net.norm(self._attend(shared, key_ok, (layers[4], layers[5]), xm=None))
                hv = self.norm_v(self._attend(shared, key_ok, self.value_layers, xm=None))
        w = key_ok.to(hx.dtype)[..., None]
        g = (hx * w).sum(1) / torch.clamp(w.sum(1), min=1.0)
        ctx = hx[:, :S]
        g = g + self._emb(net.dec_emb, dec).to(g.dtype) + self._emb(net.mode_emb, torch.ones_like(dec)).to(g.dtype)

        # ---- candidate scoring ----
        def ref_post(col):
            a = ci[..., col]
            ok = (a >= 0) & (a < n_tok[:, None])
            a0 = torch.where(ok, a, torch.zeros_like(a))
            r = torch.where(core[bi, a0][..., None], ctx[bi, a0].to(e.dtype), e[bi, a0])
            return torch.where(ok[..., None], r, net.none_ref.to(e.dtype).expand(B, C, -1))

        ha, hb = ref_post(1), ref_post(2)
        act_post = act + hx[:, S + N_POOLS:].to(act.dtype) if self.unified_cand else act
        zc = torch.cat([ha, hb, act_post.to(ha.dtype), g[:, None, :].to(ha.dtype).expand(B, C, -1)], -1)
        score_c = net.cand_mlp(zc).squeeze(-1)
        score_m = net.cand_mlp_m(zc).squeeze(-1)
        if cfg.future_head:
            fh = net.fh_pred(zc)
            score_c = score_c + net.fh_res(fh).squeeze(-1)
        else:
            fh = torch.zeros(B, C, cfg.fh_dims, device=dev, dtype=score_c.dtype)
        logits = torch.where(is_macro[:, None], score_m, score_c)
        if self.cand_attn:
            X = net.ca_in(zc)
            dt = X.dtype
            kb = torch.where(
                cand_ok,
                torch.log(cand_mult.clamp(min=1.0)).to(dt) if cand_mult is not None else torch.zeros_like(cand_ok, dtype=dt),
                torch.full_like(cand_ok, float("-inf"), dtype=dt),
            )
            self_bias = torch.where(cand_ok[:, None, :, None], kb[:, None, None, :], torch.zeros((), dtype=dt, device=dev))
            if self.cand_edge_bias:
                a_ok = cand_ok & (ci[..., 1] >= 0) & (ci[..., 1] < n_tok[:, None])
                b_ok = cand_ok & (ci[..., 2] >= 0) & (ci[..., 2] < n_tok[:, None])
                a_w = torch.where(a_ok, ci[..., 1], torch.full_like(ci[..., 1], -1))
                b_w = torch.where(b_ok, ci[..., 2], torch.full_like(ci[..., 2], -1))
                act_w = torch.where(cand_ok, ci[..., 0], torch.full_like(ci[..., 0], -1))
                cid_w = torch.where(cand_ok, ci[..., 3], torch.zeros_like(ci[..., 3]))
                cost_w = torch.where(cand_ok, cf[..., 0].to(dt), torch.zeros_like(cf[..., 0], dtype=dt))
                dmg_w = torch.where(cand_ok, cf[..., 6].to(dt), torch.zeros_like(cf[..., 6], dtype=dt))
                blk_w = torch.where(cand_ok, cf[..., 8].to(dt), torch.zeros_like(cf[..., 8], dtype=dt))
                pv = (cand_ok[:, :, None] & cand_ok[:, None, :]).to(dt)
                feat = torch.stack(
                    [
                        ((a_w[:, :, None] >= 0) & (a_w[:, :, None] == a_w[:, None, :])).to(dt),
                        ((b_w[:, :, None] >= 0) & (b_w[:, :, None] == b_w[:, None, :])).to(dt),
                        ((act_w[:, :, None] >= 0) & (act_w[:, :, None] == act_w[:, None, :])).to(dt),
                        ((cid_w[:, :, None] > 0) & (cid_w[:, :, None] == cid_w[:, None, :])).to(dt),
                        cost_w[:, :, None] + cost_w[:, None, :],
                        dmg_w[:, :, None] + dmg_w[:, None, :],
                        blk_w[:, :, None] + blk_w[:, None, :],
                    ],
                    -1,
                ) * pv[..., None]
                eb = net.ca_edge_mlp(feat).permute(0, 3, 1, 2) * pv[:, None].to(dt)
                self_bias = self_bias + eb.to(self_bias.dtype)
            for blk in net.ca_blocks:
                X = blk(X, self_bias, None, None, None)
            X = net.ca_norm(X)
            ca_res = torch.where(is_macro[:, None], net.ca_out_m(X).squeeze(-1), net.ca_out(X).squeeze(-1))
            logits = logits + ca_res.to(logits.dtype)
        if self.cand_zero_sum:
            ck_f = cand_ok.to(logits.dtype)
            mean_lg = (torch.where(cand_ok, logits, torch.zeros_like(logits)).sum(1) / ck_f.sum(1).clamp(min=1.0))[:, None]
            logits = logits - mean_lg
        logits = torch.where(cand_ok, logits, torch.full_like(logits, float("-inf")))
        has_cand = cand_ok.any(1)
        ar_c = torch.arange(C, device=dev)
        logits = torch.where((~has_cand)[:, None] & (ar_c[None, :] == 0), torch.zeros_like(logits), logits)

        # ---- value ----
        if self.public_value_head:
            value = net.value_pub(g.to(net.value_pub[0].weight.dtype)).squeeze(-1).reshape(B)
            aux_out = torch.zeros(B, 2, device=dev, dtype=value.dtype)
            return logits, value, aux_out, fh

        is_draw = (role == 0).to(e.dtype)
        dw = torch.exp(-4.0 * tok_priv[..., 0]) * is_draw
        top = (dw[..., None] * e).sum(1) / torch.clamp(dw.sum(1), min=1e-6)[:, None]
        priv = net.priv_proj(top)
        pe = self._vemb_f("id_emb", tok_priv[..., :2])  # [B, S, 2, d]
        pv = net.priv_enc(pe.flatten(2))
        priv = priv + (is_glob * pv).sum(1)
        roll = ((kind == int(TK.MOVE)) & (tok_priv[..., 1] > 0) & (tok_priv[..., 0] > 0.5) & valid).to(e.dtype)[..., None]
        priv = priv + (roll * net.priv_roll(self._vemb("id_emb", ids))).sum(1)
        if cfg.future_content:
            fut = (role == -5).to(e.dtype)[..., None]
            off = torch.clamp(torch.round(tok_feats_raw[..., 0]), 0, 2)
            cat_ = torch.clamp(torch.round(tok_feats_raw[..., 1]), 0, 4)
            order = torch.clamp(torch.round(tok_feats_raw[..., 2]), 0, 7)
            weak = (tok_feats_raw[..., 3] > 0.5).to(torch.float32)
            code = ((off * 5 + cat_) * 8 + order) * 2 + weak
            hfut = F.gelu(net.fut_in(torch.cat([self._emb(net.fut_emb, ids), self._emb_f(net.fut_slot, code)], -1)))
            nf = fut.sum(1)
            pooled = (fut * hfut).sum(1) / torch.clamp(nf, min=1.0)
            priv = priv + net.fut_out(pooled)
        xv = torch.cat([g.to(priv.dtype), priv], -1)  # [B, 2d]
        if self.value_layers is None:
            combat_value = net.value_mlp(xv)
        else:
            gv = (hv * w).sum(1) / torch.clamp(w.sum(1), min=1.0)
            gv = gv + self._emb(net.dec_emb, dec).to(gv.dtype) + self._emb(net.mode_emb, torch.ones_like(dec)).to(gv.dtype)
            combat_value = self.value_head(torch.cat([gv.to(priv.dtype), priv], -1))
        value = torch.where(is_macro[:, None], net.value_mlp_m(xv), combat_value).reshape(B)
        if cfg.value_hl and not self.hl_beta_zero:
            z = torch.where(is_macro[:, None], net.value_hl_m(xv), net.value_hl(xv))
            v_hl = z.softmax(-1) @ net.hl_centers
            value = value + net.hl_beta * (v_hl.reshape(B) - value)
        aux_out = net.value_aux(xv) if cfg.combat_aux else torch.zeros(B, 2, device=dev, dtype=value.dtype)
        return logits, value, aux_out, fh
