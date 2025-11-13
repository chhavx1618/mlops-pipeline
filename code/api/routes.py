import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

from flask import Flask, request, jsonify, send_file, Response
from werkzeug.utils import secure_filename
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from ...config import Config
from ...models import Database, ModelMetadata, InferenceResult
from ...services.inference_engine import InferenceEngine
from ...services.async_queue import AsyncQueue

# Initialize logger
logger = logging.getLogger(__name__)

def create_routes(app: Flask, db: Database, engine: InferenceEngine, async_queue: AsyncQueue):
    """
    Register API routes
    
    Args:
        app: Flask application instance
        db: Database instance
        engine: InferenceEngine instance
        async_queue: AsyncQueue instance
    """
    # Health check endpoint
    @app.route('/health', methods=['GET'])
    def health_check():
        """Health check endpoint"""
        status = {
            'status': 'healthy' if engine.runner else 'no_model',
            'timestamp': datetime.now().isoformat(),
            'version': '1.0.0',
            'services': {
                'database': 'ok',
                'inference': 'ok' if engine.runner else 'no_model',
                'async_processing': 'enabled' if async_queue.enabled else 'disabled'
            }
        }
        return jsonify(status)
    
    # Model management endpoints
    @app.route('/api/models', methods=['GET'])
    def list_models():
        """List all registered models"""
        models = db.list_models()
        return jsonify([asdict(m) for m in models])
    
    @app.route('/api/models/active', methods=['GET'])
    def get_active_model():
        """Get the currently active model"""
        model = db.get_active_model()
        if not model:
            return jsonify({'error': 'No active model'}), 404
        return jsonify(asdict(model))
    
    @app.route('/api/models/<int:version>', methods=['GET'])
    def get_model(version: int):
        """Get details for a specific model version"""
        model = db.get_model_by_version(version)
        if not model:
            return jsonify({'error': 'Model not found'}), 404
        return jsonify(asdict(model))
    
    @app.route('/api/models/upload', methods=['POST'])
    def upload_model():
        """Upload and register a new model"""
        if 'model' not in request.files:
            return jsonify({'error': 'No model file provided'}), 400
        
        file = request.files['model']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if not file.filename.endswith('.eim'):
            return jsonify({'error': 'Only .eim files are supported'}), 400
        
        # Save the uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = Path(Config.UPLOAD_DIR) / f"temp_{int(datetime.now().timestamp())}_{filename}"
        file.save(temp_path)
        
        try:
            # Register the model
            notes = request.form.get('notes', '')
            version = db.register_model(temp_path, notes)
            
            # Activate the new model if requested or if no active model
            activate = request.form.get('activate', 'true').lower() == 'true'
            if activate or not db.get_active_model():
                db.activate_model(version)
                engine.load_active_model()
            
            return jsonify({
                'status': 'success',
                'version': version,
                'activated': activate
            })
            
        except Exception as e:
            logger.error(f"Failed to upload model: {e}")
            return jsonify({'error': str(e)}), 500
            
        finally:
            # Clean up temporary file
            if temp_path.exists():
                temp_path.unlink()
    
    # Inference endpoints
    @app.route('/api/predict', methods=['POST'])
    def predict():
        """Run inference on an image"""
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        # Save the uploaded file
        filename = secure_filename(file.filename)
        input_path = Path(Config.UPLOAD_DIR) / f"{int(time.time())}_{filename}"
        output_path = Path(Config.OUTPUT_DIR) / f"result_{filename}"
        
        file.save(input_path)
        
        try:
            # Check if async processing is requested and available
            use_async = request.form.get('async', 'false').lower() == 'true' \
                      and async_queue.enabled
            
            if use_async:
                # Queue the job for async processing
                if async_queue.enqueue(input_path, output_path):
                    return jsonify({
                        'status': 'queued',
                        'job_id': str(output_path),
                        'queue_size': async_queue.get_queue_size()
                    })
                else:
                    # Fall back to sync processing if queuing fails
                    logger.warning("Async processing failed, falling back to sync")
            
            # Process synchronously
            result = engine.predict(input_path)
            engine.visualize_detections(input_path, result, output_path)
            
            # Prepare response
            response = {
                'status': 'success',
                'model_version': result.model_version,
                'inference_time': result.inference_time,
                'detections': result.detections,
                'output_path': f"/api/results/{output_path.name}"
            }
            
            return jsonify(response)
            
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/results/<path:filename>')
    def get_result(filename: str):
        """Get the result of an inference"""
        result_path = Path(Config.OUTPUT_DIR) / filename
        if not result_path.exists():
            return jsonify({'error': 'Result not found'}), 404
        
        return send_file(
            result_path,
            mimetype='image/jpeg',
            as_attachment=False
        )
    
    # Metrics endpoint for Prometheus
    @app.route('/metrics')
    def metrics():
        """Prometheus metrics endpoint"""
        return Response(
            generate_latest(),
            mimetype=CONTENT_TYPE_LATEST
        )
    
    # Add a simple dashboard for monitoring
    @app.route('/')
    def dashboard():
        """Simple dashboard for monitoring"""
        active_model = db.get_active_model()
        models = db.list_models()
        
        return f"""
        <html>
            <head><title>PCB Defect Detection</title></head>
            <body>
                <h1>PCB Defect Detection System</h1>
                <h2>Active Model: {active_model.version if active_model else 'None'}</h2>
                
                <h3>Registered Models</h3>
                <ul>
                    {''.join(f'<li>v{m.version}: {m.filename} (Active: {m.is_active})</li>' for m in models)}
                </ul>
                
                <h3>System Status</h3>
                <p>Inference Engine: {'Ready' if engine.runner else 'Not Ready'}</p>
                <p>Async Processing: {'Enabled' if async_queue.enabled else 'Disabled'}</p>
                <p>Queue Size: {async_queue.get_queue_size() if async_queue.enabled else 'N/A'}</p>
                
                <h3>API Endpoints</h3>
                <ul>
                    <li><a href="/health">Health Check</a></li>
                    <li><a href="/api/models">List Models</a></li>
                    <li><a href="/metrics">Metrics</a></li>
                </ul>
            </body>
        </html>
        """
    
    return app
