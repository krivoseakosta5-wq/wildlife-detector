import sys, platform
import torch
import ultralytics
import gradio
import cv2
import numpy as np
import PIL
import yaml

print("=== ENVIRONMENT INFO ===")
print(f"Python:        {sys.version.split()[0]}")
print(f"Platform:      {platform.platform()}")
print(f"PyTorch:       {torch.__version__}")
print(f"Torch CUDA:    {torch.version.cuda}")
print(f"CUDA available:{torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:           {torch.cuda.get_device_name(0)}")
    print(f"GPU memory:    {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"Ultralytics:   {ultralytics.__version__}")
print(f"Gradio:        {gradio.__version__}")
print(f"OpenCV:        {cv2.__version__}")
print(f"NumPy:         {np.__version__}")
print(f"Pillow:        {PIL.__version__}")
print(f"PyYAML:        {yaml.__version__}")