"""Compatibility patches kept local to this integration workspace."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeviceSafeTreeGNN(nn.Module):
    """T-BranT TreeGNN with the upstream graph math on the input device.

    The upstream implementation creates graph-global edges with hard-coded
    ``.cuda()`` calls. This local copy preserves its state-dict layout and
    computation while supporting CPU smoke tests and explicit CUDA devices.
    """
    def __init__(self, upstream):
        super().__init__()
        self.hidden_size = upstream.hidden_size
        self.layer_num = upstream.layer_num
        self.tree_node_embedding = upstream.tree_node_embedding
        self.var_embedding = upstream.var_embedding
        self.global_embedding = upstream.global_embedding
        self.GAT1 = upstream.GAT1
        self.GAT2 = upstream.GAT2
        self.glbNode = upstream.glbNode

    def forward(self, data):
        tree_feature = data.tree_feature
        edge_index = data.edge_index
        ptr = data.ptr
        counts = data.num_tree_nodes
        if not torch.is_tensor(counts):
            counts = torch.as_tensor(counts, device=tree_feature.device)
        counts = counts.reshape(-1).to(device=tree_feature.device, dtype=torch.long)
        if len(counts) != len(ptr) - 1 or int(counts.sum()) != tree_feature.shape[0]:
            raise ValueError("T-BranT graph batch metadata is inconsistent")

        var_feature = tree_feature[:, -25:]
        tree_state = tree_feature[:, :-25]
        var_feature = self.var_embedding(var_feature)
        tree_state = self.tree_node_embedding(tree_state)
        node_embedding = self.global_embedding(torch.cat((var_feature, tree_state), dim=1))

        total_nodes = int(counts.sum().item())
        global_nodes = self.glbNode.to(device=node_embedding.device, dtype=node_embedding.dtype).unsqueeze(0).expand(len(counts), -1)
        node_embedding = torch.cat((node_embedding, global_nodes), dim=0)
        edge_parts = [edge_index.to(device=node_embedding.device, dtype=torch.long)]
        for i, count_tensor in enumerate(counts):
            count = int(count_tensor.item())
            local_nodes = torch.arange(ptr[i], ptr[i + 1], device=node_embedding.device)
            if local_nodes.numel() != count:
                raise ValueError("T-BranT graph ptr/count mismatch")
            global_idx = total_nodes + i
            global_to_local = torch.stack((torch.full_like(local_nodes, global_idx), local_nodes))
            local_to_global = torch.stack((local_nodes, torch.full_like(local_nodes, global_idx)))
            edge_parts.extend((global_to_local, local_to_global))
        edge_index = torch.cat(edge_parts, dim=1)
        node_embedding = F.relu(self.GAT1(node_embedding, edge_index))
        node_embedding, attention = self.GAT2(node_embedding, edge_index, return_attention_weights=True)
        return node_embedding[total_nodes:, :], attention


def make_device_safe_tbrant(policy):
    """Replace only the graph encoder; preserve loaded upstream parameters."""
    if not getattr(policy, "graph", False):
        return policy
    upstream = policy.BABSTreeGNNNet
    replacement = DeviceSafeTreeGNN(upstream)
    replacement.load_state_dict(upstream.state_dict())
    policy.BABSTreeGNNNet = replacement
    return policy
