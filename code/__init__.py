"""
MLOps PCB Defect Detection System

This module provides a complete MLOps pipeline for deploying and managing
machine learning models for PCB defect detection.
"""

__version__ = "1.0.0"
__author__ = "Your Name <your.email@example.com>"
__license__ = "MIT"

# Import key components for easier access
from .config import Config
from .models import Database, ModelMetadata, InferenceResult, PerformanceMetrics
from .services import (
    ModelRegistry,
    InferenceEngine,
    PerformanceMonitor,
    DeploymentWatcher,
    AsyncQueue
)
from .api.routes import create_routes

# Create a default application instance
app = None
db = None
engine = None
registry = None
async_queue = None
performance_monitor = None
deployment_watcher = None

def create_app():
    """
    Create and configure the application
    
    Returns:
        Flask: Configured Flask application
    """
    global app, db, engine, registry, async_queue, performance_monitor, deployment_watcher
    
    # Ensure all required directories exist
    Config.ensure_directories()
    
    # Initialize database
    db = Database(Config.DB_PATH)
    
    # Initialize services
    registry = ModelRegistry(db, Config.MODEL_REGISTRY_DIR)
    engine = InferenceEngine(db, registry)
    async_queue = AsyncQueue(engine)
    performance_monitor = PerformanceMonitor(db, engine, registry)
    deployment_watcher = DeploymentWatcher(db, registry, engine)
    
    # Create Flask app
    from flask import Flask
    app = Flask(__name__)
    
    # Configure app
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload size
    
    # Register routes
    app = create_routes(app, db, engine, async_queue)
    
    # Start background services
    async_queue.start_worker()
    performance_monitor.start()
    deployment_watcher.start()
    
    return app

def run():
    """Run the application"""
    app = create_app()
    
    try:
        app.run(
            host=Config.API_HOST,
            port=Config.API_PORT,
            debug=False,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        # Clean up resources
        if 'performance_monitor' in globals() and performance_monitor:
            performance_monitor.stop()
        if 'deployment_watcher' in globals() and deployment_watcher:
            deployment_watcher.stop()
        if 'async_queue' in globals() and async_queue:
            async_queue.stop_worker()
        if 'db' in globals() and db:
            db.close()
        print("Shutdown complete")

if __name__ == '__main__':
    run()
