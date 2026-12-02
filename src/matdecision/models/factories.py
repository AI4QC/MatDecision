"""Built-in assembly recipes. Alternative architectures register their own factory."""

from matdecision.models.decision_backbone import load_decision
from matdecision.models.fusion import MaterialDecision


def pure_model(config, task):
    if not task.supports_decision:
        raise ValueError("This task has no typed-decision option contract")
    decision = load_decision(config["decision"], task.spec["classes"])
    return MaterialDecision(decision, num_classes=task.output_dim)


def graph_model(config, task):
    from matdecision.models.gnn import load_graph_encoder, GNNClassifier

    return GNNClassifier(load_graph_encoder(config.get("graph", {})), task.output_dim)


def fusion_model(config, task):
    if not task.supports_decision:
        raise ValueError("This task has no typed-decision option contract")
    from matdecision.models.gnn import load_graph_encoder

    decision = load_decision(config["decision"], task.spec["classes"])
    graph = load_graph_encoder(config.get("graph", {}))
    if config.get("graph", {}).get("frozen", True):
        graph.requires_grad_(False)
    return MaterialDecision(
        decision,
        config.get("fusion", config["mode"]),
        graph,
        task.output_dim,
        config.get("graph_tokens", 8),
        config.get("fusion_dim", 128),
    )
