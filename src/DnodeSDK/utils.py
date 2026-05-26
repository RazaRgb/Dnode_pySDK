# utils.py
import threading
import time
import psutil

try:
    import torch
except ImportError:
    torch = None

class HardwarePoller:
    """Runs a background thread to gather system stats without blocking training."""
    def __init__(self, interval=5.0):
        self.interval = interval
        self.stats = {}
        self._stop_event = threading.Event()
        
        # Start the background thread instantly
        self.thread = threading.Thread(target=self._poll_loop, daemon=True)
        self.thread.start()

    def _poll_loop(self):
        while not self._stop_event.is_set():
            # CPU & RAM
            current_stats = {
                "cpu_percent": psutil.cpu_percent(),
                "ram_used_gb": psutil.virtual_memory().used / (1073741824),
                "ram_total_gb": psutil.virtual_memory().total / (1073741824)
            }
            
            # GPU (If PyTorch is available)
            if torch and torch.cuda.is_available():
                current_stats["gpu_enabled"] = True
                current_stats["vram_used_gb"] = torch.cuda.memory_allocated() / (1073741824)
            else:
                current_stats["gpu_enabled"] = False
                
            self.stats = current_stats
            
            time.sleep(self.interval)

    def get_latest_stats(self):
        return self.stats

    def stop(self):
        self._stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=self.interval + 1.0)
