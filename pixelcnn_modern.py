# Project 136: Modern PixelCNN Implementation
# Description: Advanced PixelCNN with modern techniques, web UI, and data management
# Features: Residual connections, gated activations, attention, proper training loop, generation

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import json
import sqlite3
from datetime import datetime
from tqdm import tqdm
import wandb
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import io
import base64
from PIL import Image
import cv2

# Configuration
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = 32  # Reduced for less memory usage
        self.learning_rate = 1e-3
        self.num_epochs = 10  # Reduced for faster training
        self.n_filters = 64  # Reduced model size
        self.n_layers = 6    # Reduced layers
        self.kernel_size = 7
        self.image_size = 28
        self.num_classes = 256  # Pixel intensity values
        self.save_dir = "checkpoints"
        self.db_path = "pixelcnn_data.db"
        self.use_wandb = False  # Set to True to enable Weights & Biases logging
        self.save_checkpoints = False  # Disable checkpoint saving to save space
        self.cleanup_old_checkpoints = True  # Auto-cleanup old files
        
        # Create directories
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs("static", exist_ok=True)
        os.makedirs("templates", exist_ok=True)

config = Config()

# Helper function for data transformation
def scale_to_255(x):
    return (x * 255).long()

# Enhanced Masked Convolution with residual connections
class MaskedConv2d(nn.Module):
    def __init__(self, mask_type, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(MaskedConv2d, self).__init__()
        assert mask_type in {'A', 'B'}
        
        self.mask_type = mask_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        
        # Create convolution layer
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        
        # Create mask
        self.register_buffer("mask", torch.ones_like(self.conv.weight.data))
        self._create_mask()
        
    def _create_mask(self):
        _, _, h, w = self.conv.weight.size()
        yc, xc = h // 2, w // 2
        
        # Mask future pixels
        self.mask[:, :, yc, xc + (self.mask_type == 'B'):] = 0
        self.mask[:, :, yc + 1:] = 0
        
    def forward(self, x):
        self.conv.weight.data *= self.mask
        return self.conv(x)

# Gated activation for better gradients
class GatedActivation(nn.Module):
    def __init__(self, channels):
        super(GatedActivation, self).__init__()
        self.channels = channels
        
    def forward(self, x):
        # Split into two parts
        x1, x2 = x.chunk(2, dim=1)
        return torch.tanh(x1) * torch.sigmoid(x2)

# Residual block with masked convolutions
class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super(ResidualBlock, self).__init__()
        
        # First masked convolution
        self.conv1 = MaskedConv2d('B', channels, channels * 2, kernel_size, padding=kernel_size // 2)
        self.gate = GatedActivation(channels)
        
        # Second masked convolution
        self.conv2 = MaskedConv2d('B', channels, channels, kernel_size, padding=kernel_size // 2)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(channels * 2)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        
        # First convolution with gated activation
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.gate(out)
        
        # Second convolution
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Residual connection
        return out + residual

# Modern PixelCNN with attention mechanism
class ModernPixelCNN(nn.Module):
    def __init__(self, input_channels=1, n_filters=128, kernel_size=7, n_layers=12):
        super(ModernPixelCNN, self).__init__()
        
        self.n_filters = n_filters
        self.n_layers = n_layers
        
        # Initial masked convolution (type A)
        self.input_conv = MaskedConv2d('A', input_channels, n_filters, kernel_size, padding=kernel_size // 2)
        
        # Residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(n_filters, kernel_size) for _ in range(n_layers)
        ])
        
        # Output convolution
        self.output_conv = MaskedConv2d('B', n_filters, 256, 1)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(n_filters, num_heads=8, batch_first=True)
        
    def forward(self, x):
        # Input convolution
        out = self.input_conv(x)
        
        # Residual blocks
        for block in self.residual_blocks:
            out = block(out)
        
        # Apply attention
        b, c, h, w = out.shape
        out_flat = out.view(b, c, h * w).transpose(1, 2)  # (b, h*w, c)
        attn_out, _ = self.attention(out_flat, out_flat, out_flat)
        out = attn_out.transpose(1, 2).view(b, c, h, w)
        
        # Output convolution
        out = self.output_conv(out)
        
        return out

# Data management with SQLite
class DataManager:
    def __init__(self, db_path):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                epoch INTEGER,
                batch INTEGER,
                loss REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS generated_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_data BLOB,
                generation_params TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def log_training(self, epoch, batch, loss):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('INSERT INTO training_logs (epoch, batch, loss) VALUES (?, ?, ?)', 
                      (epoch, batch, loss))
        conn.commit()
        conn.close()
    
    def save_generated_image(self, image_data, params):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('INSERT INTO generated_images (image_data, generation_params) VALUES (?, ?)', 
                      (image_data, json.dumps(params)))
        conn.commit()
        conn.close()
    
    def get_training_history(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT epoch, batch, loss, timestamp FROM training_logs ORDER BY timestamp')
        results = cursor.fetchall()
        conn.close()
        return results

# Training class
class PixelCNNTrainer:
    def __init__(self, config):
        self.config = config
        self.model = ModernPixelCNN(
            input_channels=1,
            n_filters=config.n_filters,
            kernel_size=config.kernel_size,
            n_layers=config.n_layers
        ).to(config.device)
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.num_epochs)
        
        self.data_manager = DataManager(config.db_path)
        
        # Initialize wandb if enabled
        if config.use_wandb:
            wandb.init(project="pixelcnn-implementation")
            wandb.watch(self.model)
    
    def load_data(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(scale_to_255)
        ])
        
        train_dataset = torchvision.datasets.MNIST(
            root='./data', train=True, transform=transform, download=True
        )
        
        test_dataset = torchvision.datasets.MNIST(
            root='./data', train=False, transform=transform, download=True
        )
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=4
        )
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=self.config.batch_size, shuffle=False, num_workers=4
        )
        
        return train_loader, test_loader
    
    def train_epoch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config.num_epochs}')
        for batch_idx, (data, _) in enumerate(pbar):
            data = data.to(self.config.device)
            targets = data.squeeze(1)
            
            # Forward pass
            outputs = self.model(data.float() / 255.0)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Log to database
            self.data_manager.log_training(epoch, batch_idx, loss.item())
            
            # Update progress bar
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
            
            # Log to wandb
            if self.config.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'batch': batch_idx,
                    'loss': loss.item()
                })
        
        return total_loss / len(train_loader)
    
    def validate(self, test_loader):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(self.config.device)
                targets = data.squeeze(1)
                
                outputs = self.model(data.float() / 255.0)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()
        
        return total_loss / len(test_loader)
    
    def train(self):
        train_loader, test_loader = self.load_data()
        
        best_loss = float('inf')
        
        for epoch in range(self.config.num_epochs):
            # Training
            train_loss = self.train_epoch(train_loader, epoch)
            
            # Validation
            val_loss = self.validate(test_loader)
            
            # Learning rate scheduling
            self.scheduler.step()
            
            print(f'Epoch {epoch+1}/{self.config.num_epochs}:')
            print(f'  Train Loss: {train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            print(f'  LR: {self.scheduler.get_last_lr()[0]:.6f}')
            
            # Save best model (only if enabled)
            if val_loss < best_loss:
                best_loss = val_loss
                if self.config.save_checkpoints:
                    self.save_checkpoint(epoch, val_loss, is_best=True)
            
            # Log to wandb
            if self.config.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'learning_rate': self.scheduler.get_last_lr()[0]
                })
    
    def save_checkpoint(self, epoch, loss, is_best=False):
        if not self.config.save_checkpoints:
            return
            
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'config': self.config.__dict__
        }
        
        filename = f'checkpoint_epoch_{epoch}.pth'
        if is_best:
            filename = 'best_model.pth'
        
        torch.save(checkpoint, os.path.join(self.config.save_dir, filename))
        
        # Cleanup old checkpoints if enabled
        if self.config.cleanup_old_checkpoints and not is_best:
            self._cleanup_old_checkpoints()
    
    def _cleanup_old_checkpoints(self):
        """Remove old checkpoint files to save space"""
        try:
            checkpoint_files = [f for f in os.listdir(self.config.save_dir) 
                              if f.startswith('checkpoint_epoch_') and f.endswith('.pth')]
            if len(checkpoint_files) > 3:  # Keep only 3 most recent
                checkpoint_files.sort()
                for old_file in checkpoint_files[:-3]:
                    os.remove(os.path.join(self.config.save_dir, old_file))
        except Exception as e:
            print(f"Warning: Could not cleanup old checkpoints: {e}")
    
    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return checkpoint['epoch'], checkpoint['loss']
    
    def generate_image(self, size=(28, 28), temperature=1.0):
        """Generate a new image using the trained model"""
        self.model.eval()
        
        with torch.no_grad():
            # Start with random noise
            image = torch.zeros(1, 1, size[0], size[1]).to(self.config.device)
            
            for i in range(size[0]):
                for j in range(size[1]):
                    # Get predictions for current pixel
                    output = self.model(image.float() / 255.0)
                    pixel_logits = output[0, :, i, j]
                    
                    # Apply temperature scaling
                    pixel_logits = pixel_logits / temperature
                    
                    # Sample from the distribution
                    pixel_probs = F.softmax(pixel_logits, dim=0)
                    pixel_value = torch.multinomial(pixel_probs, 1).item()
                    
                    # Set the pixel value
                    image[0, 0, i, j] = pixel_value
            
            return image[0, 0].cpu().numpy()

# Web UI using Flask
app = Flask(__name__)
CORS(app)

# Global trainer instance
trainer = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/train', methods=['POST'])
def start_training():
    global trainer
    try:
        trainer = PixelCNNTrainer(config)
        trainer.train()
        return jsonify({'status': 'success', 'message': 'Training completed'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/generate', methods=['POST'])
def generate_image():
    global trainer
    if trainer is None:
        return jsonify({'status': 'error', 'message': 'Model not trained yet'})
    
    try:
        data = request.get_json()
        temperature = data.get('temperature', 1.0)
        
        # Generate image
        image_array = trainer.generate_image(temperature=temperature)
        
        # Convert to base64 for web display
        img = Image.fromarray(image_array.astype(np.uint8))
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        return jsonify({
            'status': 'success',
            'image': img_str,
            'temperature': temperature
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/history')
def get_training_history():
    if trainer is None:
        return jsonify({'status': 'error', 'message': 'No training data available'})
    
    try:
        history = trainer.data_manager.get_training_history()
        return jsonify({'status': 'success', 'data': history})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    print("🚀 Starting Modern PixelCNN Implementation")
    print(f"Device: {config.device}")
    print(f"Model parameters: {sum(p.numel() for p in ModernPixelCNN().parameters()):,}")
    
    # Start web server
    print("🌐 Starting web server on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
