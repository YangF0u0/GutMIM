"""Tree-distance embedding primitives shared with the established taxonomy prior."""
import math
import torch
from torch import nn
from gutmim.taxonomy import TaxonomyPool
class EdgePathEmbedding(nn.Module):
    def __init__(self, pool: TaxonomyPool, dim: int):
        super().__init__()
        parents = [int(node["parent_node_id"]) for node in pool.nodes]
        self.register_buffer("parents", torch.tensor(parents, dtype=torch.long))
        self.register_buffer("path_node_ids", self._path_table(pool), persistent=False)
        self._level_buffer_names: list[str] = []
        for depth in range(1, max(int(node["depth"]) for node in pool.nodes) + 1):
            node_ids = [node_id for node_id, node in enumerate(pool.nodes) if int(node["depth"]) == depth]
            name = f"level_node_ids_{depth}"
            self.register_buffer(name, torch.tensor(node_ids, dtype=torch.long), persistent=False)
            self._level_buffer_names.append(name)
        self.edges = nn.Parameter(torch.randn(len(parents), dim) / math.sqrt(dim))

    @staticmethod
    def _path_table(pool: TaxonomyPool) -> torch.Tensor:
        table = torch.full((pool.node_count, 7), -1, dtype=torch.long)
        table[:, 0] = 0
        for node_id, node in enumerate(pool.nodes):
            path = [int(value) for value in node.get("path_node_ids", ())]
            table[node_id, 1 : len(path) + 1] = torch.tensor(path, dtype=torch.long)
        return table

    def node_embeddings(self) -> torch.Tensor:
        values = self.edges.new_zeros(self.edges.shape)
        for name in self._level_buffer_names:
            node_ids = getattr(self, name)
            values = values.index_copy(0, node_ids, values[self.parents[node_ids]] + self.edges[node_ids])
        return values


def _pair_targets(path_table: torch.Tensor, depths: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_ancestors = path_table[left]
    right_ancestors = path_table[right]
    levels = torch.arange(path_table.shape[1], dtype=torch.long)
    common = left_ancestors.eq(right_ancestors) & left_ancestors.ge(0) & right_ancestors.ge(0)
    lca_depth = torch.where(common, levels, torch.full_like(levels, -1)).amax(dim=-1)
    return (depths[left] + depths[right] - 2 * lca_depth).float()
