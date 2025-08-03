import os
import json
from datetime import datetime
from typing import Dict, Any, Optional
from torch.utils.tensorboard import SummaryWriter


class Logger:
    """Simple logger for training metrics."""
    
    def __init__(self, log_dir: str, use_tensorboard: bool = True):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.metrics = {}
        self.use_tensorboard = use_tensorboard
        
        if use_tensorboard:
            self.writer = SummaryWriter(log_dir)
        
    def log_scalar(self, key: str, value: float, step: int):
        """Log a scalar metric."""
        if key not in self.metrics:
            self.metrics[key] = []
        
        self.metrics[key].append({'step': step, 'value': value})
        
        if self.use_tensorboard:
            self.writer.add_scalar(key, value, step)
    
    def log_dict(self, metrics: Dict[str, float], step: int):
        """Log multiple metrics at once."""
        for key, value in metrics.items():
            self.log_scalar(key, value, step)
    
    def save_config(self, config: Dict[str, Any]):
        """Save experiment configuration."""
        config_path = os.path.join(self.log_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def close(self):
        """Close the logger."""
        if self.use_tensorboard:
            self.writer.close()
        
        # Save metrics to JSON
        metrics_path = os.path.join(self.log_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)