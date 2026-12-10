"""Train-only reference subtree and identity registry construction."""
from pathlib import Path
from typing import Any, Mapping, Sequence
import hashlib
import json
from gutmim.taxonomy import (TaxonomyPool, TaxonomyResolutionError, ROOT_NODE_ID, TAXONOMY_DIMENSION,
    MODEL_RANKS, USER_DATA_IDENTITY_SCHEMA as DATA_IDENTITY_SCHEMA,
    USER_TASK_VOCABULARY_SCHEMA as DATA_TASK_VOCABULARY_SCHEMA)

def build_task_vocabulary(train_identities: Sequence[Mapping[str, Any]], all_identities: Sequence[Mapping[str, Any]], output_path: str | Path, *, pool: TaxonomyPool) -> Path:
    """Use train-confirmed reference nodes and their ancestors as the loss tree."""
    all_by_key: dict[str, dict[str, Any]] = {}
    for row in all_identities:
        key = str(row["data_taxon_key"])
        global_id = int(row.get("confirmed_reference_node_id", 0))
        if global_id and (not key.startswith(pool.identity_namespace + ":") or key != f"{pool.identity_namespace}:{global_id}" or global_id >= pool.node_count):
            raise TaxonomyResolutionError(f"invalid confirmed reference identity: {key}")
        if not global_id and not key.startswith("raw:"):
            raise TaxonomyResolutionError(f"unresolved identity must retain its raw feature key: {key}")
        source_ids = set(str(value) for value in row.get("source_ids", ()) if str(value))
        previous = all_by_key.get(key)
        if previous is None:
            all_by_key[key] = {"data_taxon_key": key, "confirmed_reference_node_id": global_id, "source_ids": sorted(source_ids)}
        elif int(previous["confirmed_reference_node_id"]) != global_id:
            raise TaxonomyResolutionError(f"identity maps to conflicting reference nodes: {key}")
        else:
            previous["source_ids"] = sorted(set(previous["source_ids"]) | source_ids)

    train_keys = {str(row["data_taxon_key"]) for row in train_identities}
    if not train_keys or not train_keys.issubset(all_by_key):
        raise TaxonomyResolutionError("train identities must be in the complete registry")
    ordered_train = sorted(train_keys)
    global_ids = {ROOT_NODE_ID}
    for key in ordered_train:
        global_id = int(all_by_key[key]["confirmed_reference_node_id"])
        if global_id:
            global_ids.update(int(value) for value in pool.nodes[global_id]["path_node_ids"])
    ordered_global = [ROOT_NODE_ID] + sorted(global_ids - {ROOT_NODE_ID}, key=lambda value: (int(pool.nodes[value]["depth"]), value))
    local_by_global = {global_id: local_id for local_id, global_id in enumerate(ordered_global)}
    parents = [local_by_global[int(pool.nodes[global_id]["parent_node_id"])] if global_id else ROOT_NODE_ID for global_id in ordered_global]
    depths = [int(pool.nodes[global_id]["depth"]) for global_id in ordered_global]
    level_nodes = [[local_id for local_id, depth in enumerate(depths) if depth == level] for level in range(1, TAXONOMY_DIMENSION + 1)]
    if any(not nodes for nodes in level_nodes):
        raise TaxonomyResolutionError("train-confirmed reference subtree does not cover all model ranks")
    data_id_by_key = {key: index + 1 for index, key in enumerate(ordered_train)}
    residual_id_by_key = dict(data_id_by_key)
    task_by_key = {}
    levels_by_key = {}
    terminal_by_node = [0] * len(ordered_global)
    for key in ordered_train:
        global_id = int(all_by_key[key]["confirmed_reference_node_id"])
        if not global_id:
            continue
        local_id = local_by_global[global_id]
        task_by_key[key] = local_id
        path = [local_by_global[int(value)] for value in pool.nodes[global_id]["path_node_ids"]]
        levels_by_key[key] = path + [-1] * (TAXONOMY_DIMENSION - len(path))
        terminal_by_node[local_id] = data_id_by_key[key]
    train_sources: dict[str, set[str]] = {key: set() for key in ordered_train}
    for row in train_identities:
        train_sources[str(row["data_taxon_key"])].update(str(value) for value in row.get("source_ids", ()) if str(value))
    registry = [{"data_taxon_id": data_id_by_key[key], "data_taxon_key": key,
                 "confirmed_reference_node_id": all_by_key[key]["confirmed_reference_node_id"],
                 "reference_path": list(pool.nodes[int(all_by_key[key]["confirmed_reference_node_id"])]["labels"]) if all_by_key[key]["confirmed_reference_node_id"] else [],
                 "source_ids": sorted(train_sources[key]),
                 "source_count": len(train_sources[key]),
                 "residual_id": residual_id_by_key[key]} for key in ordered_train]
    core = {
        "schema": DATA_TASK_VOCABULARY_SCHEMA,
        "identity_schema": DATA_IDENTITY_SCHEMA,
        "identity_contract": pool.identity_contract,
        "identity_namespace": pool.identity_namespace,
        "pool_fingerprint": pool.pool_fingerprint,
        "reference_sha256": pool.reference_sha256,
        "ranks": list(MODEL_RANKS),
        "levels": [{"rank": MODEL_RANKS[level], "task_node_ids": nodes,
                    "reference_node_ids": [ordered_global[node] for node in nodes],
                    "class_count": len(nodes)} for level, nodes in enumerate(level_nodes)],
        "task_node_keys": ["ROOT"] + [f"{pool.identity_namespace}:{global_id}" for global_id in ordered_global[1:]],
        "task_to_reference_node_ids": ordered_global,
        "task_parent_node_ids": parents,
        "task_node_depths": depths,
        "task_to_data_taxon_ids": terminal_by_node,
        "data_identity_registry": registry,
        "task_node_by_data_taxon_key": task_by_key,
        "level_ids_by_data_taxon_key": levels_by_key,
        "residual_id_by_data_taxon_key": residual_id_by_key,
        "train_data_taxon_keys": ordered_train,
        "identity": "confirmed reference node or unresolved raw feature; train-only reference subtree",
    }
    identity_definition = [
        {"data_taxon_id": row["data_taxon_id"], "data_taxon_key": row["data_taxon_key"],
         "confirmed_reference_node_id": row["confirmed_reference_node_id"]}
        for row in registry
    ]
    core["data_identity_fingerprint"] = hashlib.sha256(json.dumps({"registry": identity_definition, "identity_schema": DATA_IDENTITY_SCHEMA}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    task_definition = {key: value for key, value in core.items() if key != "data_identity_registry"}
    core["task_fingerprint"] = hashlib.sha256(json.dumps(task_definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    target = Path(output_path).expanduser().resolve()
    target.write_text(json.dumps(core, indent=2), encoding="utf-8")
    return target
