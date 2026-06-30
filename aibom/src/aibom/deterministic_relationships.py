# Copyright 2026 Cisco Systems, Inc. and its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Deterministic relationship extraction from component metadata.

Derives USES_TOOL, USES_MODEL, and USES_MCP_SERVER edges from CST data
already captured by Tier 1+2 scanners, without requiring LLM inference.

This module runs between Stage 2 (cross-ref) and Stage 3 (agentic) in the
scan pipeline. It uses metadata fields that ``kb_enrichment_scanner`` and
``config_scanner`` already attach to detected components:

- ``metadata["arguments"]`` — call kwargs including ``tools=``, ``model=``
- ``metadata["tool_kwarg"]`` — tool name extracted from a ``tools=`` kwarg
- ``metadata["enclosing_call"]`` — qualified name of the call that created
  the component
- ``metadata["kb_id"]`` — DuckDB catalog match
- ``metadata["assigned_target"]`` — LHS variable of the assignment
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from .models.enums import AIComponentType, RelationshipType
from .models.scan import AIComponent, ComponentRelationship

_LOGGER = logging.getLogger(__name__)

_TOOL_KWARG_NAMES = frozenset({"tools", "functions", "tool_choice"})
_MODEL_KWARG_NAMES = frozenset({"model", "model_name", "model_id", "deployment_name"})
_MEMORY_KWARG_NAMES = frozenset({"checkpointer", "memory", "chat_memory", "conversation_memory"})

_AGENT_TYPES = frozenset({
    AIComponentType.AGENT,
    AIComponentType.AGENT_PROXY,
})

_MODEL_TYPES = frozenset({
    AIComponentType.MODEL,
    AIComponentType.EMBEDDING,
    AIComponentType.LLM_ENDPOINT,
})

_MCP_SERVER_TYPE = AIComponentType.MCP_SERVER
_MCP_CLIENT_TYPE = AIComponentType.MCP_CLIENT


def _extract_variable_name(val: Any) -> str | None:
    """Extract a clean variable name from CST sentinel values."""
    if not isinstance(val, str):
        return None
    if val.startswith("VARIABLE:"):
        return val.removeprefix("VARIABLE:")
    if val.startswith("ATTRIBUTE:"):
        return val.removeprefix("ATTRIBUTE:").rsplit(".", 1)[-1]
    return None


def _extract_tool_names_from_args(arguments: dict[str, Any]) -> list[str]:
    """Pull tool names from tools=/functions= kwargs in call arguments."""
    names: list[str] = []
    for kwarg in _TOOL_KWARG_NAMES:
        val = arguments.get(kwarg)
        if val is None:
            continue
        if isinstance(val, list):
            for item in val:
                n = _extract_variable_name(item)
                if n:
                    names.append(n)
                elif isinstance(item, str) and not item.startswith(("'", '"')):
                    names.append(item)
        elif isinstance(val, str):
            n = _extract_variable_name(val)
            if n:
                names.append(n)
    return names


def _extract_model_name_from_args(arguments: dict[str, Any]) -> str | None:
    """Pull model identifier from model= kwargs in call arguments."""
    for kwarg in _MODEL_KWARG_NAMES:
        val = arguments.get(kwarg)
        if isinstance(val, str) and val and not val.startswith(("VARIABLE:", "ATTRIBUTE:")):
            return val
    pos0 = arguments.get("_pos_0")
    if isinstance(pos0, str) and pos0 and not pos0.startswith(("VARIABLE:", "ATTRIBUTE:")):
        if any(hint in pos0.lower() for hint in ("gpt", "claude", "gemini", "llama", "openai:", "anthropic")):
            return pos0
    return None


def _extract_memory_name_from_args(arguments: dict[str, Any]) -> str | None:
    """Pull memory/checkpointer reference from kwargs."""
    for kwarg in _MEMORY_KWARG_NAMES:
        val = arguments.get(kwarg)
        if val is None:
            continue
        n = _extract_variable_name(val) if isinstance(val, str) else None
        if n:
            return n
        if isinstance(val, str) and val:
            return val
    return None


def extract_deterministic_relationships(
    components: list[AIComponent],
) -> list[ComponentRelationship]:
    """Derive relationships from metadata already on detected components.

    Returns a list of ``ComponentRelationship`` edges that can be derived
    without LLM inference, using only the CST data stored in component
    metadata by Tier 1+2 scanners.
    """
    tool_index: dict[str, AIComponent] = {}
    model_index: dict[str, AIComponent] = {}
    memory_index: dict[str, AIComponent] = {}
    mcp_server_index: dict[str, AIComponent] = {}
    agents: list[AIComponent] = []
    mcp_clients: list[AIComponent] = []

    for comp in components:
        ct = comp.component_type
        name_lower = comp.name.lower().strip()

        if ct == AIComponentType.TOOL:
            tool_index[name_lower] = comp
            tool_index[comp.name] = comp
        elif ct in _MODEL_TYPES:
            model_index[name_lower] = comp
            model_index[comp.name] = comp
            if comp.model_name:
                model_index[comp.model_name.lower().strip()] = comp
                model_index[comp.model_name] = comp
        elif ct == AIComponentType.MEMORY:
            memory_index[name_lower] = comp
            memory_index[comp.name] = comp
        elif ct == _MCP_SERVER_TYPE:
            mcp_server_index[name_lower] = comp
            mcp_server_index[comp.name] = comp

        if ct in _AGENT_TYPES:
            agents.append(comp)
        elif ct == _MCP_CLIENT_TYPE:
            mcp_clients.append(comp)

    relationships: list[ComponentRelationship] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def _add_rel(
        source: AIComponent,
        target: AIComponent,
        rel_type: RelationshipType,
    ) -> None:
        edge_key = (source.instance_id, target.instance_id, rel_type.value)
        if edge_key in seen_edges:
            return
        seen_edges.add(edge_key)
        relationships.append(
            ComponentRelationship(
                source_instance_id=source.instance_id,
                target_instance_id=target.instance_id,
                relationship_type=rel_type,
                label=rel_type.value,
                source_name=source.name,
                target_name=target.name,
                source_type=source.component_type,
                target_type=target.component_type,
            )
        )

    for agent in agents:
        meta = agent.metadata or {}
        arguments = meta.get("arguments", {})
        if not isinstance(arguments, dict):
            continue

        tool_names = _extract_tool_names_from_args(arguments)
        for tname in tool_names:
            target = tool_index.get(tname) or tool_index.get(tname.lower().strip())
            if target:
                _add_rel(agent, target, RelationshipType.USES_TOOL)

        model_name = _extract_model_name_from_args(arguments)
        if model_name:
            target = (
                model_index.get(model_name)
                or model_index.get(model_name.lower().strip())
            )
            if target:
                _add_rel(agent, target, RelationshipType.USES_MODEL)

        memory_name = _extract_memory_name_from_args(arguments)
        if memory_name:
            target = (
                memory_index.get(memory_name)
                or memory_index.get(memory_name.lower().strip())
            )
            if target:
                _add_rel(agent, target, RelationshipType.USES_MEMORY)

    for comp in components:
        if comp.component_type in _AGENT_TYPES:
            continue
        meta = comp.metadata or {}
        arguments = meta.get("arguments", {})
        if not isinstance(arguments, dict):
            continue

        model_name = _extract_model_name_from_args(arguments)
        if model_name:
            target = (
                model_index.get(model_name)
                or model_index.get(model_name.lower().strip())
            )
            if target and target.instance_id != comp.instance_id:
                _add_rel(comp, target, RelationshipType.USES_MODEL)

    for client in mcp_clients:
        meta = client.metadata or {}
        arguments = meta.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}

        for key in ("server_params", "command", "server_name", "server"):
            val = arguments.get(key)
            if val is None:
                continue
            name = _extract_variable_name(val) if isinstance(val, str) else val
            if isinstance(name, str):
                target = (
                    mcp_server_index.get(name)
                    or mcp_server_index.get(name.lower().strip())
                )
                if target:
                    _add_rel(client, target, RelationshipType.USES_MCP_SERVER)

    _derive_same_file_model_relationships(components, model_index, seen_edges, relationships)

    if relationships:
        _LOGGER.info(
            "Deterministic relationship extraction: %d edge(s) derived",
            len(relationships),
        )
    return relationships


def _derive_same_file_model_relationships(
    components: list[AIComponent],
    model_index: dict[str, AIComponent],
    seen_edges: set[tuple[str, str, str]],
    relationships: list[ComponentRelationship],
) -> None:
    """Link agents/tools to model components in the same file.

    When an agent and a model appear in the same file and no explicit
    kwarg-based USES_MODEL edge was found, create an inferred edge.
    This handles patterns like LangGraph where the model is created
    separately and passed into the graph via a closure.
    """
    by_file: dict[str, list[AIComponent]] = defaultdict(list)
    for comp in components:
        if comp.file_path:
            by_file[comp.file_path].append(comp)

    for file_path, file_comps in by_file.items():
        file_models = [c for c in file_comps if c.component_type in _MODEL_TYPES]
        file_agents = [c for c in file_comps if c.component_type in _AGENT_TYPES]

        if len(file_models) == 1 and file_agents:
            model = file_models[0]
            for agent in file_agents:
                edge_key = (agent.instance_id, model.instance_id, RelationshipType.USES_MODEL.value)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    relationships.append(
                        ComponentRelationship(
                            source_instance_id=agent.instance_id,
                            target_instance_id=model.instance_id,
                            relationship_type=RelationshipType.USES_MODEL,
                            label=RelationshipType.USES_MODEL.value,
                            source_name=agent.name,
                            target_name=model.name,
                            source_type=agent.component_type,
                            target_type=model.component_type,
                        )
                    )
