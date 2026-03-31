"""Streamlit components for rendering probe-scored tokens."""


def score_to_color(prob: float) -> str:
    """Map a hallucination probability to a CSS color."""
    if prob < 0.3:
        return "#2ecc71"  # green
    elif prob < 0.6:
        return "#f39c12"  # yellow/orange
    else:
        return "#e74c3c"  # red


def render_scored_tokens(tokens: list[dict]) -> str:
    """Render a list of {token, prob} dicts as color-coded HTML."""
    html_parts = []
    for t in tokens:
        color = score_to_color(t["prob"])
        token_text = t["token"].replace("<", "&lt;").replace(">", "&gt;")
        tooltip = f'title="prob: {t["prob"]:.3f}"'
        html_parts.append(
            f'<span style="background-color: {color}; padding: 1px 2px; '
            f'border-radius: 3px; color: white; font-family: monospace;" '
            f'{tooltip}>{token_text}</span>'
        )
    return "".join(html_parts)


def render_stats(stats: dict) -> str:
    """Render generation statistics as markdown."""
    return (
        f"**{stats['total_tokens']}** tokens | "
        f"**{stats['flagged_count']}** flagged ({stats['flagged_pct']:.1%}) | "
        f"avg confidence: **{stats['avg_prob']:.3f}**"
    )


def render_latency_comparison(timing: dict) -> str:
    """Render probe latency vs estimated LLM-as-judge latency."""
    probe_ms = timing.get("probe_ms", 0)
    gen_ms = timing.get("generation_ms", 0)
    # LLM-as-judge typically takes 2-8 seconds per guardrail check
    llm_judge_ms = 5000

    return (
        f"**Latency:** Probe: **{probe_ms:.0f}ms** | "
        f"Generation: {gen_ms:.0f}ms | "
        f"LLM-as-judge (est.): ~{llm_judge_ms:,}ms "
        f"(**{llm_judge_ms / max(probe_ms, 1):.0f}x slower**)"
    )


def render_legend() -> str:
    """Render the color legend as HTML."""
    return (
        '<div style="margin-top: 10px; font-size: 14px;">'
        '<span style="background-color: #2ecc71; color: white; padding: 2px 8px; border-radius: 3px;">Likely Factual (&lt; 0.3)</span> '
        '<span style="background-color: #f39c12; color: white; padding: 2px 8px; border-radius: 3px;">Uncertain (0.3-0.6)</span> '
        '<span style="background-color: #e74c3c; color: white; padding: 2px 8px; border-radius: 3px;">Likely Hallucinated (&gt; 0.6)</span>'
        "</div>"
    )
