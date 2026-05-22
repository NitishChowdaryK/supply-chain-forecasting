"""Export a process graph to Mermaid, Graphviz DOT, and Lucidchart-importable CSV.

Lucidchart's standard import CSV uses these columns:
    Id, Name, Shape Library, Page ID, Contained By, Line Source, Line Destination,
    Source Arrow, Destination Arrow, Status, Text Area 1
We emit a minimal subset that Lucidchart imports cleanly.
"""
from __future__ import annotations

import csv
from pathlib import Path

import networkx as nx


def to_mermaid(g: nx.DiGraph) -> str:
    lines = ["flowchart LR"]
    for n, data in g.nodes(data=True):
        label = data.get("label", n)
        lines.append(f'    {n}["{label}"]')
    for u, v in g.edges():
        lines.append(f"    {u} --> {v}")
    return "\n".join(lines)


def to_dot(g: nx.DiGraph) -> str:
    lines = ["digraph SupplyChain {", "  rankdir=LR;",
             '  node [shape=box, style="rounded,filled", fillcolor="#eef"];']
    swimlanes: dict[str, list[str]] = {}
    for n, data in g.nodes(data=True):
        label = data.get("label", n).replace('"', '\\"')
        lines.append(f'  {n} [label="{label}"];')
        swimlanes.setdefault(data.get("swimlane", "Other"), []).append(n)
    for lane, members in swimlanes.items():
        safe = lane.replace(" ", "_")
        lines.append(f"  subgraph cluster_{safe} {{")
        lines.append(f'    label="{lane}"; color="#888";')
        for m in members:
            lines.append(f"    {m};")
        lines.append("  }")
    for u, v in g.edges():
        lines.append(f"  {u} -> {v};")
    lines.append("}")
    return "\n".join(lines)


def to_lucidchart_csv(g: nx.DiGraph, out_path: Path) -> Path:
    """Write a Lucidchart-importable CSV (node rows + edge rows)."""
    out_path = Path(out_path)
    fields = [
        "Id", "Name", "Shape Library", "Page ID", "Contained By",
        "Line Source", "Line Destination", "Source Arrow",
        "Destination Arrow", "Status", "Text Area 1",
    ]
    rows: list[dict] = []
    id_map: dict[str, int] = {}
    for i, (n, data) in enumerate(g.nodes(data=True), start=1):
        id_map[n] = i
        rows.append({
            "Id": i,
            "Name": "Process",
            "Shape Library": "Flowchart Shapes",
            "Page ID": 1,
            "Contained By": "",
            "Line Source": "",
            "Line Destination": "",
            "Source Arrow": "",
            "Destination Arrow": "",
            "Status": data.get("swimlane", ""),
            "Text Area 1": data.get("label", n),
        })
    next_id = len(id_map) + 1
    for u, v in g.edges():
        rows.append({
            "Id": next_id,
            "Name": "Line",
            "Shape Library": "",
            "Page ID": 1,
            "Contained By": "",
            "Line Source": id_map[u],
            "Line Destination": id_map[v],
            "Source Arrow": "None",
            "Destination Arrow": "Arrow",
            "Status": "",
            "Text Area 1": "",
        })
        next_id += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return out_path
