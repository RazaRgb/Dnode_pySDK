import sys
import time
import queue
import threading
import requests

from .utils import HardwarePoller

class OutputRedirector:
    def __init__(self, original_stream, log_queue):
        self.original_stream = original_stream
        self.log_queue = log_queue

    def write(self, message):
        self.original_stream.write(message)
        # Avoid putting just empty newlines or empty spaces to reduce queue spam
        if message.strip():
            self.log_queue.put(message)

    def flush(self):
        self.original_stream.flush()

class Watcher:
    def __init__(self, api_key, api_url="http://localhost:8080/api/runtime/telemetry", interval=5.0):
        self.api_url = api_url
        self.interval = interval
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        # Queues for buffered data
        self.log_queue = queue.Queue()
        self.batch_queue = queue.Queue()
        
        # Redirect stdout and stderr
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        sys.stdout = OutputRedirector(sys.stdout, self.log_queue)
        sys.stderr = OutputRedirector(sys.stderr, self.log_queue)
        
        # Spin up the hardware monitor immediately in the background
        self.hardware = HardwarePoller(interval=self.interval)
        
        # Spin up the telemetry sender thread
        self._stop_event = threading.Event()
        self.telemetry_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
        self.telemetry_thread.start()

    def _telemetry_loop(self):
        while not self._stop_event.is_set():
            time.sleep(self.interval)
            
            # Drain logs
            logs = []
            while not self.log_queue.empty():
                try:
                    logs.append(self.log_queue.get_nowait())
                except queue.Empty:
                    break
                    
            # Drain batch data
            batches = []
            while not self.batch_queue.empty():
                try:
                    batches.append(self.batch_queue.get_nowait())
                except queue.Empty:
                    break
                    
            # Hardware stats
            sys_stats = self.hardware.get_latest_stats()
            
            payload = {
                "hardware": sys_stats,
                "logs": logs,
                "batches": batches
            }
            
            # Talk to the Go backend
            try:
                # We can use a slightly longer timeout here since it's in a background thread
                requests.post(self.api_url, json=payload, headers=self.headers, timeout=2.0)
            except requests.exceptions.RequestException:
                # Ignore network errors in background loop
                pass

    def on_batch_end(self, epoch, model, optimizer, loss):
        # Enqueue the ML metrics to avoid blocking the training loop
        self.batch_queue.put({
            "epoch": epoch, 
            "loss": float(loss)
        })

    def get_layer_weights(self, model, layer_name):
        """
        Returns the complete weight data of a specific model layer by name as a nested list.
        Returns None if the layer is not found or has no weights.
        """
        for name, module in model.named_modules():
            if name == layer_name:
                if hasattr(module, 'weight') and module.weight is not None:
                    return module.weight.detach().cpu().numpy().tolist()
                return None
        return None

    def close(self):
        """Clean up threads and restore standard output."""
        # Restore stdout/stderr
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr
        
        # Stop threads
        self.hardware.stop()
        self._stop_event.set()
        if self.telemetry_thread.is_alive():
            self.telemetry_thread.join(timeout=self.interval + 1.0)
