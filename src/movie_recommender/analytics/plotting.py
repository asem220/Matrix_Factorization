"""Small plotting helpers without optional third-party plotting dependencies."""

from __future__ import annotations

from pathlib import Path


def save_loss_curve_svg(losses: list[float], path: str | Path, title: str = "PMF training loss") -> None:
    """Save a simple SVG line chart for model convergence.

    Args:
        losses: Loss values ordered by epoch.
        path: Destination SVG path.
        title: Chart title.

    Raises:
        ValueError: If no losses are provided.
    """
    if not losses:
        raise ValueError("losses must contain at least one value")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    width = 900
    height = 520
    margin_left = 80
    margin_right = 30
    margin_top = 55
    margin_bottom = 70
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    min_loss = min(losses)
    max_loss = max(losses)
    if min_loss == max_loss:
        min_loss -= 1.0
        max_loss += 1.0

    denom_x = max(len(losses) - 1, 1)
    denom_y = max_loss - min_loss
    points = []
    for epoch_index, loss in enumerate(losses):
        x = margin_left + (epoch_index / denom_x) * plot_width
        y = margin_top + (1.0 - ((loss - min_loss) / denom_y)) * plot_height
        points.append(f"{x:.2f},{y:.2f}")

    x_axis_y = margin_top + plot_height
    y_axis_x = margin_left
    last_epoch = len(losses)
    midpoint_epoch = max(1, (last_epoch + 1) // 2)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{width / 2:.0f}" y="28" text-anchor="middle" font-family="Arial, sans-serif" font-size="22" fill="#202124">{title}</text>
  <line x1="{y_axis_x}" y1="{margin_top}" x2="{y_axis_x}" y2="{x_axis_y}" stroke="#333333" stroke-width="1.5"/>
  <line x1="{margin_left}" y1="{x_axis_y}" x2="{margin_left + plot_width}" y2="{x_axis_y}" stroke="#333333" stroke-width="1.5"/>
  <polyline points="{' '.join(points)}" fill="none" stroke="#1f77b4" stroke-width="3"/>
  <circle cx="{points[-1].split(',')[0]}" cy="{points[-1].split(',')[1]}" r="4" fill="#1f77b4"/>
  <text x="{width / 2:.0f}" y="{height - 18}" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" fill="#333333">Epoch</text>
  <text x="22" y="{height / 2:.0f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" fill="#333333" transform="rotate(-90 22 {height / 2:.0f})">Loss</text>
  <text x="{margin_left}" y="{height - 45}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#333333">1</text>
  <text x="{margin_left + (midpoint_epoch - 1) / denom_x * plot_width:.2f}" y="{height - 45}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#333333">{midpoint_epoch}</text>
  <text x="{margin_left + plot_width}" y="{height - 45}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#333333">{last_epoch}</text>
  <text x="{margin_left - 10}" y="{margin_top + 5}" text-anchor="end" font-family="Arial, sans-serif" font-size="13" fill="#333333">{max_loss:.4f}</text>
  <text x="{margin_left - 10}" y="{x_axis_y + 5}" text-anchor="end" font-family="Arial, sans-serif" font-size="13" fill="#333333">{min_loss:.4f}</text>
</svg>
"""
    output_path.write_text(svg, encoding="utf-8")
