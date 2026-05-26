import requests
import time
#import ipywidgets as widgets
#from IPython.display import display, clear_output

# Import the sidecar thread from your utils file
from .utils import HardwarePoller

class Watcher:
    def __init__(self, api_key, api_url="http://localhost:8080/api/telemetry"):
        self.api_url = api_url
        self.paused = False
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        # Spin up the hardware monitor immediately in the background
        self.hardware = HardwarePoller(interval=5.0)

    def on_epoch_end(self, epoch, model, optimizer, loss):
        # 1. grab hardware stats from memory
        sys_stats = self.hardware.get_latest_stats()
        
        # 2. Bundle it with the ML metrics
        payload = {
            "epoch": epoch, 
            "loss": float(loss),
            "hardware": sys_stats
        }
        
        # 3. Talk to the Go backend
        try:
            response = requests.post(self.api_url, json=payload, headers=self.headers, timeout=0.15)
            action = response.json().get("action")
        except requests.exceptions.RequestException:
            action = "continue"

        # 4. Trigger intervention if Go says the model is failing
        if action == "pause":
            self._trigger_intervention(optimizer, loss)

    def _trigger_intervention(self, optimizer, current_loss):
        """Freezes the loop and renders the UI."""
        self.paused = True
        
        # ... (Insert the ipywidgets slider and while loop logic here) ...
        print("Model paused. Waiting for user intervention...")
        while self.paused:
            time.sleep(0.1)
