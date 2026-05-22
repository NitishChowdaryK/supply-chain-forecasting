"""Build a process graph for the end-to-end supply chain."""
from __future__ import annotations

import networkx as nx


def supply_chain_graph() -> nx.DiGraph:
    """A canonical Plan -> Source -> Make -> Deliver -> Return process graph."""
    g = nx.DiGraph()

    nodes = [
        ("forecast",   {"label": "Demand Forecast",       "swimlane": "Plan"}),
        ("mrp",        {"label": "MRP Run",                "swimlane": "Plan"}),
        ("po",         {"label": "Issue Purchase Order",   "swimlane": "Source"}),
        ("recv",       {"label": "Receive & QA",           "swimlane": "Source"}),
        ("rm_stock",   {"label": "Raw Material Inventory", "swimlane": "Source"}),
        ("prod",       {"label": "Production",             "swimlane": "Make"}),
        ("wip",        {"label": "WIP Inventory",          "swimlane": "Make"}),
        ("fg_stock",   {"label": "Finished Goods Inv.",    "swimlane": "Make"}),
        ("pick_pack",  {"label": "Pick / Pack",            "swimlane": "Deliver"}),
        ("ship",       {"label": "Ship to Customer",       "swimlane": "Deliver"}),
        ("returns",    {"label": "Returns / RMA",          "swimlane": "Return"}),
    ]
    g.add_nodes_from(nodes)

    edges = [
        ("forecast", "mrp"),
        ("mrp", "po"),
        ("po", "recv"),
        ("recv", "rm_stock"),
        ("rm_stock", "prod"),
        ("prod", "wip"),
        ("wip", "fg_stock"),
        ("fg_stock", "pick_pack"),
        ("pick_pack", "ship"),
        ("ship", "returns"),
        ("returns", "rm_stock"),
    ]
    g.add_edges_from(edges)
    return g
