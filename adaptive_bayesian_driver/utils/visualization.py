"""
Visualization utilities for adaptive Bayesian learning.

Reconstructed from stub — provides plotting helpers for surprise signals,
context uncertainty, bias trajectories and performance curves.
"""

import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# Lazy imports so the module can be loaded even without matplotlib
try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False
    logger.warning("matplotlib not available — visualization functions will be no-ops")


def _require_mpl() -> None:
    if not _MPL_AVAILABLE:
        raise ImportError("matplotlib is required for visualization. Install with: pip install matplotlib")


# ---------------------------------------------------------------------------
# Individual signal plots
# ---------------------------------------------------------------------------

def plot_surprise_signals(surprise_signals: List[float],
                          adaptive_thresholds: Optional[List[float]] = None,
                          title: str = "Surprise Signals",
                          ax=None) -> None:
    """
    Plot surprise signals over time with optional adaptive threshold overlay.

    Args:
        surprise_signals: Time-series of surprise values.
        adaptive_thresholds: Optional adaptive threshold values.
        title: Plot title.
        ax: Existing matplotlib axes to draw on.
    """
    _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3))

    steps = range(len(surprise_signals))
    ax.plot(steps, surprise_signals, label="Surprise", color="steelblue", alpha=0.8)
    if adaptive_thresholds:
        ax.plot(steps, adaptive_thresholds, label="Threshold", color="tomato",
                linestyle="--", alpha=0.7)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Surprise")
    ax.legend()


def plot_context_uncertainty(context_uncertainty: List[float],
                             title: str = "Context Uncertainty",
                             ax=None) -> None:
    """
    Plot context uncertainty over time.

    Args:
        context_uncertainty: Time-series of uncertainty values.
        title: Plot title.
        ax: Existing matplotlib axes.
    """
    _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3))

    ax.fill_between(range(len(context_uncertainty)), context_uncertainty,
                    alpha=0.4, color="orange")
    ax.plot(context_uncertainty, color="darkorange", linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Uncertainty")
    ax.set_ylim(0, 1)


def plot_bias_trajectory(bias_history: List[float],
                         title: str = "Environmental Bias",
                         ax=None) -> None:
    """
    Plot the time-varying directional bias.

    Args:
        bias_history: Sequence of bias values in [0, 1].
        title: Plot title.
        ax: Existing matplotlib axes.
    """
    _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3))

    ax.plot(bias_history, color="purple", linewidth=1.5)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Neutral")
    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Bias (P(left))")
    ax.set_ylim(0, 1)
    ax.legend()


def plot_performance(performance: List[float],
                     title: str = "Agent Performance",
                     window: int = 20,
                     ax=None) -> None:
    """
    Plot agent accuracy / performance with rolling average.

    Args:
        performance: Binary correct/incorrect per step.
        title: Plot title.
        window: Rolling average window.
        ax: Existing matplotlib axes.
    """
    _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3))

    ax.plot(performance, alpha=0.3, color="green", label="Per-step")
    if len(performance) >= window:
        rolling = np.convolve(performance, np.ones(window) / window, mode='valid')
        ax.plot(range(window - 1, len(performance)), rolling, color="darkgreen",
                linewidth=2, label=f"Rolling {window}")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.legend()


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def plot_learning_dashboard(results: Dict, save_path: Optional[str] = None) -> None:
    """
    Composite dashboard showing all key learning metrics.

    Args:
        results: Dict with keys: surprise_signals, adaptive_thresholds,
                 context_uncertainty, performance, reconstruction_errors.
                 At minimum one key must be present.
        save_path: If provided, save figure to this path.
    """
    _require_mpl()
    panels = [k for k in ['surprise_signals', 'context_uncertainty',
                           'performance', 'reconstruction_errors']
              if k in results and results[k]]
    n = max(len(panels), 1)
    fig = plt.figure(figsize=(14, 3 * n))
    gs = gridspec.GridSpec(n, 1, hspace=0.45)

    for i, key in enumerate(panels):
        ax = fig.add_subplot(gs[i])
        data = results[key]
        thresholds = results.get('adaptive_thresholds') if key == 'surprise_signals' else None

        if key == 'surprise_signals':
            plot_surprise_signals(data, thresholds, ax=ax)
        elif key == 'context_uncertainty':
            plot_context_uncertainty(data, ax=ax)
        elif key == 'performance':
            plot_performance(data, ax=ax)
        elif key == 'reconstruction_errors':
            ax.plot(data, color="sienna", alpha=0.8)
            ax.set_title("Reconstruction Errors")
            ax.set_xlabel("Time Step")
            ax.set_ylabel("Error")

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=150)
        logger.info("Dashboard saved to %s", save_path)
    plt.tight_layout()

