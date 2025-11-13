import hashlib
import logging
import stat
import time
from pathlib import Path
from typing import Optional
import threading

from ..models import Database, ModelMetadata

class ModelRegistry:
    """Handles model registration and versioning"""
    
    def __init__(self, db: Database, registry_dir: Path):
        """
        Initialize the model registry
        
        Args:
            db: Database instance
            registry_dir: Directory to store registered models
        """
        self.db = db
        self.registry_dir = registry_dir
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.file_lock = threading.Lock()
    
    def compute_hash(self, filepath: Path) -> str:
        """
        Compute SHA-256 hash of a file
        
        Args:
            filepath: Path to the file
            
        Returns:
            str: SHA-256 hash of the file
        """
        sha256 = hashlib.sha256()
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()
    
    def safe_copy_file(self, source_path: Path, dest_path: Path) -> bool:
        """
        Safely copy a file with proper error handling and permissions
        
        Args:
            source_path: Source file path
            dest_path: Destination file path
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            with open(source_path, 'rb') as src:
                data = src.read()
            
            temp_path = dest_path.with_suffix('.tmp')
            with open(temp_path, 'wb') as dst:
                dst.write(data)
            
            # Set executable permissions
            os.chmod(temp_path, 
                    stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR | 
                    stat.S_IRGRP | stat.S_IXGRP | 
                    stat.S_IROTH | stat.S_IXOTH)
            
            # Atomic move
            if dest_path.exists():
                dest_path.unlink()
            temp_path.rename(dest_path)
            
            return True
            
        except Exception as e:
            logging.error(f"Failed to copy file: {e}")
            if 'temp_path' in locals() and temp_path.exists():
                try:
                    temp_path.unlink()
                except:
                    pass
            return False
    
    def register_model(self, source_path: Path, notes: str = "") -> int:
        """
        Register a new model in the registry
        
        Args:
            source_path: Path to the model file
            notes: Optional notes about the model
            
        Returns:
            int: Version number of the registered model
        """
        with self.file_lock:
            file_hash = self.compute_hash(source_path)
            filename = source_path.name
            
            # Check if model already exists
            existing_version = self._get_version_by_hash(file_hash)
            if existing_version:
                logging.info(f"Model with same hash already exists as v{existing_version}")
                return existing_version
            
            # Register in database
            version = self.db.register_model(filename, file_hash, notes)
            
            # Copy to registry
            dest_path = self.registry_dir / f"model_v{version}.eim"
            
            if not self.safe_copy_file(source_path, dest_path):
                raise RuntimeError("Failed to copy model file to registry")
            
            logging.info(f"Model registered: v{version} ({filename})")
            return version
    
    def _get_version_by_hash(self, file_hash: str) -> Optional[int]:
        """
        Get model version by its file hash
        
        Args:
            file_hash: SHA-256 hash of the model file
            
        Returns:
            Optional[int]: Model version if found, None otherwise
        """
        conn = self.db.get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT version FROM models WHERE file_hash = ?', (file_hash,))
        row = cursor.fetchone()
        return row[0] if row else None
    
    def get_model_path(self, version: int) -> Path:
        """
        Get the filesystem path for a model version
        
        Args:
            version: Model version number
            
        Returns:
            Path: Path to the model file
        """
        return self.registry_dir / f"model_v{version}.eim"
    
    def activate_model(self, version: int) -> bool:
        """
        Activate a specific model version
        
        Args:
            version: Model version to activate
            
        Returns:
            bool: True if activation was successful
        """
        model_path = self.get_model_path(version)
        
        if not model_path.exists():
            logging.error(f"Model v{version} not found in registry")
            return False
        
        self.db.activate_model(version)
        self.db.log_deployment_event(version, "ACTIVATE", "Manual activation")
        
        logging.info(f"Model v{version} activated")
        return True
    
    def get_active_model_path(self) -> Optional[Path]:
        """
        Get the path to the currently active model
        
        Returns:
            Optional[Path]: Path to the active model, or None if no active model
        """
        active = self.db.get_active_model()
        if active:
            return self.get_model_path(active.version)
        return None
