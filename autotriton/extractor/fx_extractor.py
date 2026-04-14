"""FX-based extractor -- supplementary graph extraction when the module is traceable."""

from __future__ import annotations

import torch


def try_fx_extract(module: torch.nn.Module, op_name: str) -> str | None:
    """Attempt to symbolically trace *module* and extract a graph representation.

    This is supplementary information for the refinement LLM, not the primary
    extraction path.  If tracing fails (common for dynamic control flow), the
    function returns ``None`` rather than raising.

    Parameters
    ----------
    module:
        The PyTorch nn.Module (or submodule) to trace.
    op_name:
        Name of the target op; used to locate the relevant node in the graph.

    Returns
    -------
    A string representation of the FX graph, or ``None`` if tracing fails.
    """
    try:
        traced = torch.fx.symbolic_trace(module)
    except Exception:
        return None

    graph_str = str(traced.graph)

    # Try to find the specific node matching op_name.
    op_lower = op_name.lower().replace("::", ".").replace("_", "")
    matching_nodes: list[str] = []

    for node in traced.graph.nodes:
        node_name = str(node.name).lower().replace("_", "")
        node_target = str(getattr(node, "target", "")).lower().replace("_", "")
        if op_lower in node_name or op_lower in node_target:
            matching_nodes.append(
                f"  Node: {node.name}, op={node.op}, target={node.target}, "
                f"args={node.args}, kwargs={node.kwargs}"
            )

    header = f"# FX Graph for module (op_name={op_name})\n"
    if matching_nodes:
        header += f"# Matching nodes:\n" + "\n".join(matching_nodes) + "\n\n"
    else:
        header += f"# No node directly matching '{op_name}' found.\n\n"

    # Include the full readable graph and generated code.
    parts = [header, "## Graph:\n", graph_str, "\n"]

    try:
        code = traced.code
        parts.extend(["\n## Generated code:\n", code])
    except Exception:
        pass

    return "".join(parts)
