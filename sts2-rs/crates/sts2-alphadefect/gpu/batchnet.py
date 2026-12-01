"""A padded-batch form of `experiments/advisor/framenet.py`'s FrameNet: the v32260 PolicyValueNet's run-mode forward over B frames
at once, with no data-dependent shapes or host syncs (so a batch is one stream of kernel launches, and can be a CUDA graph).

Inputs, padded to S tokens and C candidates per frame:
  header [B,34] long, tok_ints [B,S,5] long, tok_feats [B,S,22] f32 (raw), tok_priv [B,S,2] f32, n_tok [B] long,
  cand_ints [B,C,5] long, cand_feats [B,C,14] f32 (raw)
Outputs: logits [B,C] (padded candidates are garbage), value [B], aux [B,2], fh [B,C,5].

Each frame's result is FrameNet's (the graph the ONNX export, and so tract, runs): padded tokens are masked out of every
cross-token sum, the attention's keys and the owner / pool one-hots, and a padded key's -1e9 bias is an exact zero weight.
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
        assert not (cfg.macro_attend or cfg.oracle or cfg.recycle or cfg.obs_v29), "unsupported config"
        assert cfg.obs_v16 and cfg.obs_v17 and cfg.obs_v18 and cfg.obs_v19, "expects obs_v16..v19"
        self.net = net
        self.cfg = cfg
        self.encoder_bf16 = bf16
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

    @staticmethod
    def _emb_f(table: nn.Embedding, x: torch.Tensor) -> torch.Tensor:
        idx = torch.round(torch.clamp(x, 0.0, float(table.num_embeddings - 1))).to(torch.long)
        return F.embedding(idx, table.weight)

    def _attend(self, x: torch.Tensor, key_ok: torch.Tensor, layers) -> torch.Tensor:
        """The encoder stack over x [B, L, d]; keys with key_ok [B, L] False are masked (FrameNet._attend, batched)."""
        B, L, d = x.shape
        H = self.cfg.heads
        dh = d // H
        bias = torch.where(key_ok, torch.zeros_like(key_ok, dtype=x.dtype), torch.full_like(key_ok, -1e9, dtype=x.dtype))[:, None, None, :]
        for layer in layers:
            h = layer.norm1(x)
            qkv = F.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
            q = q.reshape(B, L, H, dh).transpose(1, 2)
            k = k.reshape(B, L, H, dh).transpose(1, 2)
            v = v.reshape(B, L, H, dh).transpose(1, 2)
            att = torch.softmax(q @ k.transpose(2, 3) / (dh ** 0.5) + bias, -1)
            o = (att @ v).transpose(1, 2).reshape(B, L, d)
            x = x + layer.self_attn.out_proj(o)
            x = x + layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
        return x

    def forward(self, header, tok_ints, tok_feats_raw, tok_priv, n_tok, cand_ints, cand_feats_raw):
        net, cfg = self.net, self.cfg
        vs = cfg.vocab_size
        B, S = tok_ints.shape[:2]
        C = cand_ints.shape[1]
        dev = tok_ints.device
        kind, ids, zone, owner, aux = (tok_ints[..., j] for j in range(5))           # [B, S]
        ar = torch.arange(S, device=dev)
        valid = ar[None, :] < n_tok[:, None]                                         # [B, S]
        tfa = squash(tok_feats_raw)
        cf = squash(cand_feats_raw)
        dec = header[:, 1]
        in_combat = header[:, 11]
        is_macro = (in_combat == 0) & (dec != int(DK.COMBAT)) & (dec != int(DK.GAME_OVER)) & (dec != int(DK.STUCK))   # [B]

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
        role = torch.where(valid, role, torch.full_like(role, -99))                 # padding: no role at all
        core = role == -1

        # ---- token embeddings: token-local, over the flattened [B*S] tokens ----
        fk = kind.reshape(-1)
        tf = tfa.reshape(B * S, -1)
        raw = tok_feats_raw.reshape(B * S, -1)
        tf, tf27 = tf[:, :20], tf[:, 20:22]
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
        e = (self._emb(net.id_emb, fids) + self._emb(net.aux_emb, faux) + kemb + self._emb(net.zone_emb, zone.reshape(-1))
             + net.feat(tf[:, :16]) + net._feat_tail(tf, fk)
             + F.embedding(fids.clamp(0, vs - 1), self.content) + F.embedding(faux.clamp(0, vs - 1), self.content))
        v11 = net.feat_v11(tf_new)
        e = torch.where((fk == int(TK.COMBAT_STAT))[:, None], v11 + kemb, e + v11)
        e = e + net.feat_v13(tf13) + net.feat_v14(tf14) + net.feat_v15(tf15)
        e = e + net.feat_v16(tf16[:, 12:15])
        gain = ((fk == int(TK.OPTION)) & (raw[:, 15] > 0)).to(e.dtype)[:, None]
        e = e + gain * (self._emb_f(net.aux_emb, raw[:, 15]) * net.gain_gate)
        e = e + net.pw_order(tf17[:, 7:8])
        e = e + net.map_v18(tf18[:, 16:19])
        e = e + net.feat_v19(torch.cat([tf19[:, 8:12], tf19[:, 16:20]], -1))
        if cfg.obs_v27:
            e = e + net.feat_v27(tf27)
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
        gvec = (self._emb(net.boss_emb, gb).sum(1) + self._emb(net.boss2_emb, gb[:, 1]) + net.hist_lin(hist)
                + self._emb(net.hist_n_emb, gl[:, 0]) + self._emb(net.hist_e_emb, gl[:, 1]) + net.stage_lin(stage)
                + net.draw_lin(draw_f) + net.shop_lin(shop_f) + net.v18_lin(v18_f) + net.v19_lin(v19_f))   # [B, d]
        is_glob = ((kind == int(TK.GLOBAL)) & valid).to(e.dtype)[..., None]          # [B, S, 1]
        enc = (role == -4).to(e.dtype)[..., None]
        encv = (self._emb(net.enc_next, ids) * tfa[..., 5:6] + self._emb(net.enc_bag, ids) * tfa[..., 4:5]
                + self._emb(net.enc_seen, ids) * tfa[..., 3:4])
        enc_sum = (enc * encv).sum(1)                                                # [B, d]
        has_glob = is_glob.sum((1, 2)) > 0
        e = e + is_glob * (gvec + torch.where(has_glob[:, None], enc_sum, torch.zeros_like(enc_sum)))[:, None, :]

        # ---- powers -> owner creature, move previews -> owner monster ----
        valid_owner = (owner >= 0) & (owner < n_tok[:, None]) & valid
        own_oh = ((owner[..., None] == ar[None, None, :]) & valid_owner[..., None]).to(e.dtype)    # [B, S(src), S(dst)]
        mv = net.move_out(F.gelu(net.move_in(e)))
        pw = e + net.bind_pw_out(F.gelu(net.bind_pw_in(e)))
        ret = (kind == int(TK.POWER)) & (tfa[..., 19] > 0)
        pw = torch.where(ret[..., None], pw * net.ret_gate, pw)
        bridge = (kind == int(TK.POWER)) & (tfa[..., 18] > 0)
        pw = torch.where(bridge[..., None], pw * net.bridge_gate, pw)
        locked = (kind == int(TK.POWER)) & (tfa[..., 17] > 0)
        pw = torch.where(locked[..., None], pw * net.shop_gate, pw)
        is_pw = (role == -2).to(e.dtype)[..., None]
        is_mv = (role == -3).to(e.dtype)[..., None]
        ot = own_oh.transpose(1, 2)
        e = e + ot @ (pw * is_pw) + ot @ (mv * is_mv)

        # ---- pool slots ----
        pool_oh = (role[..., None] == self.pool_ids[None, None, :]).to(e.dtype)    # [B, S, 5]
        pt = e + net.bind_pool_out(F.gelu(net.bind_pool_in(e)))
        sums = pool_oh.transpose(1, 2) @ pt                                         # [B, 5, d]
        cnt = pool_oh.sum(1)                                                         # [B, 5]
        pools = sums / torch.clamp(cnt, min=1.0)[..., None] + net.pool_emb + torch.log(1.0 + cnt)[..., None] * net.pool_n

        # ---- attention over core tokens + pool slots ----
        x = torch.cat([e, pools], 1)
        key_ok = torch.cat([core, torch.ones((B, N_POOLS), dtype=torch.bool, device=dev)], 1)
        layers = net.encoder.layers
        precision = torch.autocast(x.device.type, dtype=torch.bfloat16) if self.encoder_bf16 else nullcontext()
        with precision:
            if self.value_layers is None:
                hx = net.norm(self._attend(x, key_ok, layers))
            else:
                shared = self._attend(x, key_ok, (layers[i] for i in range(4)))
                hx = net.norm(self._attend(shared, key_ok, (layers[4], layers[5])))
                hv = self.norm_v(self._attend(shared, key_ok, self.value_layers))
        w = key_ok.to(hx.dtype)[..., None]
        g = (hx * w).sum(1) / w.sum(1)
        ctx = hx[:, :S]
        g = g + self._emb(net.dec_emb, dec) + self._emb(net.mode_emb, torch.ones_like(dec))

        # ---- candidates ----
        ci = cand_ints
        bi = torch.arange(B, device=dev)[:, None]

        def ref(col):
            a = ci[..., col]
            ok = (a >= 0) & (a < n_tok[:, None])
            a0 = torch.where(ok, a, torch.zeros_like(a))
            r = torch.where(core[bi, a0][..., None], ctx[bi, a0], e[bi, a0])
            return torch.where(ok[..., None], r, net.none_ref.expand(B, C, -1))
        ha, hb = ref(1), ref(2)
        fci = ci.reshape(B * C, -1)
        fcf = cf.reshape(B * C, -1)
        act = (self._emb(net.act_emb, fci[:, 0]) + self._emb(net.cand_id_emb, fci[:, 3]) + net.cand_feat(fcf[:, :4])
               + net._cand_tail(fcf[:, 4:8], fci[:, 0]) + net.cand_v19(fcf[:, 8:12]))
        if cfg.obs_v26:
            act = act + net.cand_v26(fcf[:, 12:14])
        zc = torch.cat([ha, hb, act.reshape(B, C, -1), g[:, None, :].expand(B, C, -1)], -1)
        score_c = net.cand_mlp(zc).squeeze(-1)
        score_m = net.cand_mlp_m(zc).squeeze(-1)
        if cfg.future_head:
            fh = net.fh_pred(zc)
            score_c = score_c + net.fh_res(fh).squeeze(-1)
        else:
            fh = torch.zeros(B, C, cfg.fh_dims, device=dev)
        logits = torch.where(is_macro[:, None], score_m, score_c)

        # ---- value: global + privileged summary ----
        is_draw = (role == 0).to(e.dtype)
        dw = torch.exp(-4.0 * tok_priv[..., 0]) * is_draw
        top = (dw[..., None] * e).sum(1) / torch.clamp(dw.sum(1), min=1e-6)[:, None]
        priv = net.priv_proj(top)
        pe = self._emb_f(net.id_emb, tok_priv[..., :2])                              # [B, S, 2, d]
        pv = net.priv_enc(pe.flatten(2))
        priv = priv + (is_glob * pv).sum(1)
        roll = ((kind == int(TK.MOVE)) & (tok_priv[..., 1] > 0) & (tok_priv[..., 0] > 0.5) & valid).to(e.dtype)[..., None]
        priv = priv + (roll * net.priv_roll(self._emb(net.id_emb, ids))).sum(1)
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
        xv = torch.cat([g, priv], -1)                                                # [B, 2d]
        if self.value_layers is None:
            combat_value = net.value_mlp(xv)
        else:
            gv = (hv * w).sum(1) / w.sum(1)
            gv = gv + self._emb(net.dec_emb, dec) + self._emb(net.mode_emb, torch.ones_like(dec))
            combat_value = self.value_head(torch.cat([gv, priv], -1))
        value = torch.where(is_macro[:, None], net.value_mlp_m(xv), combat_value).reshape(B)
        if cfg.value_hl and not self.hl_beta_zero:
            z = torch.where(is_macro[:, None], net.value_hl_m(xv), net.value_hl(xv))
            v_hl = z.softmax(-1) @ net.hl_centers
            value = value + net.hl_beta * (v_hl.reshape(B) - value)
        aux_out = net.value_aux(xv) if cfg.combat_aux else torch.zeros(B, 2, device=dev)
        return logits, value, aux_out, fh
