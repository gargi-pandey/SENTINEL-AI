import sys
import os
from flask import Flask, jsonify

app = Flask(__name__)

@app.route('/')
def index():
    """Health check endpoint"""
    return jsonify({
        "status": "running",
        "app": "SENTINEL AI - Face Recognition System",
        "version": "1.0.0",
        "environment": "Vercel"
    })

@app.route('/api/health')
def health():
    """API health check"""
    return jsonify({
        "status": "healthy",
        "message": "SENTINEL AI backend is operational"
    })

if __name__ == '__main__':
    app.run()
