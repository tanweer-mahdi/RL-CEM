import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional
import os


def plot_training_curve(
    rewards: List[float], 
    title: str = "Training Curve",
    save_path: Optional[str] = None,
    window_size: int = 10
):
    """Plot training rewards with moving average."""
    plt.figure(figsize=(10, 6))
    
    # Plot raw rewards
    plt.plot(rewards, alpha=0.3, label='Raw Rewards')
    
    # Plot moving average
    if len(rewards) >= window_size:
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        x_avg = np.arange(window_size-1, len(rewards))
        plt.plot(x_avg, moving_avg, label=f'Moving Average ({window_size})')
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_comparison(
    results: Dict[str, List[float]], 
    title: str = "Algorithm Comparison",
    save_path: Optional[str] = None
):
    """Compare multiple algorithms."""
    plt.figure(figsize=(12, 6))
    
    for label, rewards in results.items():
        plt.plot(rewards, label=label, alpha=0.7)
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()