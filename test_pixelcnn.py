#!/usr/bin/env python3
"""
Test script for Modern PixelCNN Implementation
Tests model creation, training, and generation functionality
"""

import torch
import numpy as np
import os
import sys
from pixelcnn_modern import ModernPixelCNN, PixelCNNTrainer, Config

def test_model_creation():
    """Test if the model can be created successfully"""
    print("🧪 Testing model creation...")
    
    try:
        model = ModernPixelCNN(input_channels=1, n_filters=64, n_layers=6)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✅ Model created successfully with {total_params:,} parameters")
        return True
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False

def test_forward_pass():
    """Test if the model can perform forward pass"""
    print("🧪 Testing forward pass...")
    
    try:
        model = ModernPixelCNN(input_channels=1, n_filters=64, n_layers=6)
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(1, 1, 28, 28)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        expected_shape = (1, 256, 28, 28)
        if output.shape == expected_shape:
            print(f"✅ Forward pass successful, output shape: {output.shape}")
            return True
        else:
            print(f"❌ Forward pass failed, expected {expected_shape}, got {output.shape}")
            return False
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        return False

def test_training_step():
    """Test if a single training step works"""
    print("🧪 Testing training step...")
    
    try:
        config = Config()
        config.batch_size = 4
        config.num_epochs = 1
        config.n_filters = 32
        config.n_layers = 3
        
        trainer = PixelCNNTrainer(config)
        
        # Create dummy data
        dummy_data = torch.randint(0, 256, (4, 1, 28, 28)).float() / 255.0
        dummy_targets = torch.randint(0, 256, (4, 28, 28))
        
        # Single training step
        trainer.model.train()
        outputs = trainer.model(dummy_data)
        loss = trainer.criterion(outputs, dummy_targets)
        
        trainer.optimizer.zero_grad()
        loss.backward()
        trainer.optimizer.step()
        
        print(f"✅ Training step successful, loss: {loss.item():.4f}")
        return True
    except Exception as e:
        print(f"❌ Training step failed: {e}")
        return False

def test_generation():
    """Test image generation functionality"""
    print("🧪 Testing image generation...")
    
    try:
        config = Config()
        config.n_filters = 32
        config.n_layers = 3
        
        trainer = PixelCNNTrainer(config)
        
        # Generate a small test image
        generated_image = trainer.generate_image(size=(8, 8), temperature=1.0)
        
        if generated_image.shape == (8, 8) and np.all((generated_image >= 0) & (generated_image <= 255)):
            print(f"✅ Image generation successful, shape: {generated_image.shape}")
            return True
        else:
            print(f"❌ Image generation failed, invalid output")
            return False
    except Exception as e:
        print(f"❌ Image generation failed: {e}")
        return False

def test_database():
    """Test database functionality"""
    print("🧪 Testing database operations...")
    
    try:
        from pixelcnn_modern import DataManager
        
        # Create test database
        test_db_path = "test_pixelcnn.db"
        if os.path.exists(test_db_path):
            os.remove(test_db_path)
        
        data_manager = DataManager(test_db_path)
        
        # Test logging
        data_manager.log_training(0, 0, 1.5)
        data_manager.log_training(0, 1, 1.2)
        
        # Test retrieval
        history = data_manager.get_training_history()
        
        if len(history) == 2:
            print(f"✅ Database operations successful, logged {len(history)} entries")
            os.remove(test_db_path)  # Cleanup
            return True
        else:
            print(f"❌ Database operations failed, expected 2 entries, got {len(history)}")
            return False
    except Exception as e:
        print(f"❌ Database operations failed: {e}")
        return False

def run_all_tests():
    """Run all tests and report results"""
    print("🚀 Starting Modern PixelCNN Test Suite")
    print("=" * 50)
    
    tests = [
        test_model_creation,
        test_forward_pass,
        test_training_step,
        test_generation,
        test_database
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The implementation is working correctly.")
        return True
    else:
        print("⚠️  Some tests failed. Please check the implementation.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
