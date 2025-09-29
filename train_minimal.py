#!/usr/bin/env python3
"""
Space-Efficient PixelCNN Training Script
Minimizes disk usage while training the model
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from pixelcnn_modern import ModernPixelCNN, PixelCNNTrainer, Config
import os
import shutil

def cleanup_space():
    """Clean up unnecessary files to save space"""
    print("🧹 Cleaning up space...")
    
    # Remove old checkpoints
    if os.path.exists("checkpoints"):
        for file in os.listdir("checkpoints"):
            if file.endswith('.pth') and 'best_model' not in file:
                os.remove(os.path.join("checkpoints", file))
                print(f"   Removed: {file}")
    
    # Remove old database entries (keep only last 1000)
    try:
        import sqlite3
        conn = sqlite3.connect("pixelcnn_data.db")
        cursor = conn.cursor()
        cursor.execute("DELETE FROM training_logs WHERE id NOT IN (SELECT id FROM training_logs ORDER BY timestamp DESC LIMIT 1000)")
        conn.commit()
        conn.close()
        print("   Cleaned old training logs")
    except:
        pass

def train_minimal_model():
    """Train a minimal model with space-efficient settings"""
    print("🚀 Starting Space-Efficient PixelCNN Training")
    print("=" * 50)
    
    # Configure for minimal space usage
    config = Config()
    config.batch_size = 16        # Small batch size
    config.num_epochs = 5         # Very few epochs
    config.n_filters = 32        # Small model
    config.n_layers = 3           # Few layers
    config.save_checkpoints = False  # No checkpoint saving
    config.use_wandb = False     # No external logging
    
    print(f"📊 Model Configuration:")
    print(f"   Batch Size: {config.batch_size}")
    print(f"   Epochs: {config.num_epochs}")
    print(f"   Filters: {config.n_filters}")
    print(f"   Layers: {config.n_layers}")
    print(f"   Checkpoints: {'Disabled' if not config.save_checkpoints else 'Enabled'}")
    
    # Create trainer
    trainer = PixelCNNTrainer(config)
    
    # Get model size
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"   Model Parameters: {total_params:,}")
    print(f"   Estimated Model Size: ~{total_params * 4 / 1024 / 1024:.1f} MB")
    
    print("\n🎯 Starting Training...")
    
    try:
        # Train the model
        trainer.train()
        
        print("\n✅ Training Completed Successfully!")
        print("🎨 Model is now ready for image generation!")
        
        # Clean up space
        cleanup_space()
        
        # Show final space usage
        total_size = 0
        for root, dirs, files in os.walk("."):
            for file in files:
                filepath = os.path.join(root, file)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        
        print(f"\n💾 Total Project Size: ~{total_size / 1024 / 1024:.1f} MB")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        return False

if __name__ == "__main__":
    print("💾 Space-Efficient PixelCNN Training")
    print("This will train a minimal model with minimal disk usage")
    print()
    
    # Show current space usage
    if os.path.exists("data"):
        data_size = sum(os.path.getsize(os.path.join("data", f)) 
                       for f in os.listdir("data") 
                       if os.path.isfile(os.path.join("data", f)))
        print(f"📊 MNIST Dataset Size: ~{data_size / 1024 / 1024:.1f} MB")
    
    response = input("Continue with space-efficient training? (y/n): ")
    if response.lower() == 'y':
        success = train_minimal_model()
        if success:
            print("\n🎉 Ready to generate images!")
            print("🌐 Open http://localhost:5000 to use the web interface")
        else:
            print("\n⚠️ Training failed. Check the error messages above.")
    else:
        print("Training cancelled.")
