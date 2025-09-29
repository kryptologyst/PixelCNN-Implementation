#!/bin/bash

# Modern PixelCNN Implementation - Quick Start Script
# This script sets up and runs the PixelCNN application

echo "🎨 Modern PixelCNN Implementation - Quick Start"
echo "=============================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

# Check Python version
python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Python version $python_version is too old. Please install Python 3.8+ first."
    exit 1
fi

echo "✅ Python $python_version detected"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p checkpoints static templates data

# Run tests
echo "🧪 Running tests..."
python test_pixelcnn.py

if [ $? -eq 0 ]; then
    echo "✅ All tests passed!"
else
    echo "⚠️  Some tests failed, but continuing..."
fi

# Start the application
echo "🚀 Starting Modern PixelCNN application..."
echo "🌐 Web interface will be available at: http://localhost:5000"
echo "📱 Press Ctrl+C to stop the application"
echo ""

python pixelcnn_modern.py
