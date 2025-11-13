import time
import logging
import threading
from pathlib import Path
from typing import Optional
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from prometheus_client import Counter

from ..config import Config

class DeploymentWatcher(FileSystemEventHandler):
    """Watches for new model deployments and handles activation"""
    
    def __init__(self, db, registry, engine):
        """
        Initialize the deployment watcher
        
        Args:
            db: Database instance
            registry: ModelRegistry instance
            engine: InferenceEngine instance
        """
        self.db = db
        self.registry = registry
        self.engine = engine
        self.processing = set()
        self.lock = threading.Lock()
        self.observer = None
        
        # Initialize metrics
        self.deployment_counter = Counter(
            'pcb_model_deployments_total', 
            'Model deployment events', 
            ['status']
        )
    
    def start(self):
        """Start watching the deployment directory"""
        if self.observer and self.observer.is_alive():
            return
            
        # Create deployment directory if it doesn't exist
        Config.DEPLOYMENT_WATCH_DIR.mkdir(parents=True, exist_ok=True)
        
        self.observer = Observer()
        self.observer.schedule(self, str(Config.DEPLOYMENT_WATCH_DIR), recursive=False)
        self.observer.start()
        logging.info(f"Watching for models in: {Config.DEPLOYMENT_WATCH_DIR}")
    
    def stop(self):
        """Stop watching the deployment directory"""
        if self.observer:
            self.observer.stop()
            self.observer.join()
            self.observer = None
    
    def on_created(self, event):
        """Handle new file creation events"""
        if event.is_directory:
            return
        
        filepath = Path(event.src_path)
        
        # Only process .eim files
        if filepath.suffix != '.eim':
            logging.debug(f"Ignoring non-model file: {filepath.name}")
            return
        
        # Prevent duplicate processing
        with self.lock:
            if str(filepath) in self.processing:
                return
            self.processing.add(str(filepath))
        
        try:
            self._process_new_model(filepath)
        except Exception as e:
            logging.error(f"Failed to process {filepath.name}: {e}")
            self.deployment_counter.labels(status='failed').inc()
        finally:
            with self.lock:
                self.processing.discard(str(filepath))
    
    def _process_new_model(self, filepath: Path):
        """Process a newly detected model file"""
        # Wait for file to be fully written
        if not self._wait_for_file_ready(filepath):
            logging.error(f"File not ready after timeout: {filepath.name}")
            return
        
        logging.info(f"New model detected: {filepath.name}")
        
        try:
            # Register the model
            version = self.registry.register_model(filepath, "Auto-deployed")
            
            # Get current active model
            current_active = self.db.get_active_model()
            
            # Only activate if it's a new model or we want to force activation
            if not current_active or current_active.version != version:
                logging.info(f"Activating model v{version}")
                if self.registry.activate_model(version):
                    self.engine.load_active_model()
                    self.deployment_counter.labels(status='success').inc()
                else:
                    self.deployment_counter.labels(status='failed').inc()
                    raise RuntimeError("Failed to activate model")
            else:
                logging.info(f"Model v{version} already active, skipping activation")
                self.deployment_counter.labels(status='skipped').inc()
            
            # Move to processed folder
            self._archive_processed_file(filepath)
            
            logging.info(f"Model v{version} deployment complete")
            
        except Exception as e:
            logging.error(f"Model deployment failed: {e}")
            self.deployment_counter.labels(status='error').inc()
            raise
    
    def _wait_for_file_ready(self, filepath: Path, timeout: int = 30) -> bool:
        """
        Wait for a file to be fully written
        
        Args:
            filepath: Path to the file
            timeout: Maximum time to wait in seconds
            
        Returns:
            bool: True if file is ready, False on timeout
        """
        start_time = time.time()
        last_size = -1
        
        while time.time() - start_time < timeout:
            try:
                current_size = filepath.stat().st_size
                
                # If file size hasn't changed for 1 second, consider it ready
                if current_size == last_size and current_size > 0:
                    time.sleep(1)  # Wait a bit more to be sure
                    if filepath.stat().st_size == current_size:
                        return True
                        
                last_size = current_size
                time.sleep(0.5)
                
            except (FileNotFoundError, PermissionError):
                time.sleep(0.5)
        
        # Final check
        try:
            return filepath.exists() and filepath.stat().st_size > 0
        except:
            return False
    
    def _archive_processed_file(self, filepath: Path):
        """Move processed file to archive directory"""
        processed_dir = Config.DEPLOYMENT_WATCH_DIR / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        timestamp = int(time.time())
        processed_path = processed_dir / f"{timestamp}_{filepath.name}"
        
        try:
            filepath.rename(processed_path)
            logging.debug(f"Moved {filepath.name} to {processed_path}")
        except Exception as e:
            logging.error(f"Failed to archive {filepath.name}: {e}")
            # Try to move to a temporary name to prevent reprocessing
            try:
                temp_path = filepath.with_suffix(f".{int(time.time())}.tmp")
                filepath.rename(temp_path)
                logging.warning(f"Renamed to {temp_path.name} to prevent reprocessing")
            except:
                pass
