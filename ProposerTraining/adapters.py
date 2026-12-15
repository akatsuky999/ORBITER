from __future__ import annotations

import torch
from torch import nn


class RouteAdapter(nn.Module):
    def rollout(self, batch, steps=1, mode="greedy", labels=None):
        if mode not in ("greedy", "sample", "teacher"):
            raise ValueError()
        if mode == "teacher" and labels is None:
            raise ValueError()
        context, state, decoder_input, extra = self.encode(batch)
        valid = batch["valid"]
        mask = ~valid
        batch_size = valid.shape[0]
        rows = torch.arange(batch_size, device=valid.device)
        logits_all, log_probs_all, choices, selected_logp, etas = ([], [], [], [], [])
        for k in range(steps):
            active = k < batch["n"]
            if mode == "teacher":
                active = active & (labels[:, k] != -100)
            current_mask = mask.clone()
            current_mask[~active] = True
            current_mask[~active, 0] = False
            logits, state, extra = self.step(
                decoder_input, state, current_mask, context, extra, k
            )
            logp = torch.log_softmax(logits.float(), dim=-1)
            if mode == "teacher":
                selected = labels[:, k].clamp_min(0)
                if torch.any(current_mask[rows, selected] & active):
                    raise ValueError()
            elif mode == "sample":
                selected = torch.distributions.Categorical(
                    logits=logits.float()
                ).sample()
            else:
                selected = logits.argmax(-1)
            logits_all.append(logits)
            log_probs_all.append(logp)
            choices.append(selected)
            selected_logp.append(logp[rows, selected])
            decoder_input, state, extra, eta = self.advance(
                selected, context, state, extra, k
            )
            if eta is not None:
                etas.append(eta)
            mask = mask.scatter(1, selected[:, None], True)
        return {
            "logits": torch.stack(logits_all, 1),
            "log_probs": torch.stack(log_probs_all, 1),
            "choices": torch.stack(choices, 1),
            "selected_log_probs": torch.stack(selected_logp, 1),
            "eta_quantiles": torch.stack(etas, 1) if etas else None,
        }

    def forward(self, batch):
        return self.rollout(batch, 1)["logits"][:, 0]


class LaDePointer(RouteAdapter):
    def __init__(self, name, backbone):
        super().__init__()
        self.backbone = backbone
        self.name = name

    def encode(self, batch):
        x, valid = (batch["x"], batch["valid"])
        embedded = self.backbone.sort_x_embedding(x)
        blocked_keys = (~valid)[:, None, :].expand(-1, x.shape[1], -1)
        encoded, _ = self.backbone.sort_encoder(embedded, blocked_keys)
        encoded = encoded * valid[..., None]
        pooled = encoded.sum(1) / valid.sum(1, keepdim=True)
        state = (pooled, pooled)
        return (encoded, state, torch.zeros_like(pooled), {})

    def step(self, decoder_input, state, mask, context, extra, k):
        logits, state = self.backbone.decoder.calc_logits(
            decoder_input, state, mask, context.transpose(0, 1)
        )
        return (logits, state, extra)

    def advance(self, selected, context, state, extra, k):
        rows = torch.arange(len(selected), device=selected.device)
        return (context[rows, selected], state, extra, None)


class GraphPointer(RouteAdapter):
    def __init__(self, config, num_couriers):
        super().__init__()
        self.name = "graph2route"
        self.capacity = config["capacity"]
        from .networks.graph2route.model import Graph2Route_pickup

        self.backbone = Graph2Route_pickup(
            {
                "max_task_num": config["capacity"] + config["history_steps"],
                "device": "cpu",
                "node_fea_dim": 8,
                "edge_fea_dim": 4,
                "start_fea_dim": 5,
                "hidden_size": config["hidden_size"],
                "worker_emb_dim": 20,
                "num_worker_logistics": num_couriers,
                "gcn_num_layers": config.get("graph_layers", 2),
                "k_nearest_neighbors": "n",
                "k_min_nodes": 3,
            }
        )

    def encode(self, batch):
        v, e, present = (batch["graph_v"], batch["graph_e"], batch["graph_present"])
        b, t, n, _ = v.shape
        backbone = self.backbone
        x = backbone.node_emb(v).reshape(b * t, n, -1)
        edges = backbone.edge_emb(e).reshape(b * t, n, n, -1)
        exists = present.reshape(b * t, n)
        pair = exists[:, :, None] & exists[:, None, :]
        for layer in backbone.gcn_layers:
            edge_tmp = layer.edge_feat(x, edges)
            gates = torch.sigmoid(edge_tmp) * pair[..., None]
            node_tmp = layer.node_feat(x, gates)
            x = (x + torch.relu(layer.bn_node(node_tmp))) * exists[..., None]
            edges = (edges + torch.relu(layer.bn_edge(edge_tmp))) * pair[..., None]
        packed = nn.utils.rnn.pack_padded_sequence(
            x.reshape(b, t, -1),
            batch["history_length"].cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        temporal, _ = backbone.graph_gru(packed)
        temporal, _ = nn.utils.rnn.pad_packed_sequence(
            temporal, batch_first=True, total_length=t
        )
        rows = torch.arange(b, device=v.device)
        last = batch["history_length"] - 1
        hidden = backbone.graph_linear(temporal[rows, last]).reshape(b, n, -1)
        current_v = v[rows, last]
        context = torch.cat([hidden, current_v], -1)[:, : self.capacity]
        initial = backbone.start_node_emb(batch["start"][rows, last])
        courier = batch["courier"]
        worker = torch.cat(
            [backbone.worker_emb(courier[:, 0].long()), courier[:, 1:]], -1
        )
        return (
            context,
            (torch.zeros_like(initial), torch.zeros_like(initial)),
            initial,
            {"worker": worker},
        )

    def step(self, decoder_input, state, mask, context, extra, k):
        logits, state = self.backbone.decoder.calc_logits(
            decoder_input,
            state,
            mask,
            context.transpose(0, 1),
            extra["worker"],
            torch.zeros_like(mask),
        )
        return (logits, state, extra)

    def advance(self, selected, context, state, extra, k):
        rows = torch.arange(len(selected), device=selected.device)
        return (context[rows, selected], state, extra, None)


def make_model(config, input_dim, num_couriers=1):
    name = config["model"]
    h = config["hidden_size"]
    if h <= 0 or h % (config["heads"] if name == "deeproute" else 8):
        raise ValueError
    if name == "deeproute":
        from .networks.deeproute import DeepRoute

        return LaDePointer(
            name,
            DeepRoute(
                input_dim,
                h,
                config["heads"],
                config["layers"],
                config["normalization"],
                config["feedforward"],
                config["clipping"],
                config["glimpses"],
            ),
        )
    if name == "drl4route":
        from .networks.drl4route import RoutePredictionAgent

        return LaDePointer(
            name, RoutePredictionAgent({"hidden_size": h, "sort_x_size": input_dim})
        )
    if input_dim != 8:
        raise ValueError
    if name == "graph2route":
        return GraphPointer(config, num_couriers)
    if name == "mrgrp":
        from .mrgrp_adapter import PickupMRGRP

        return PickupMRGRP(config, num_couriers)
    raise ValueError
