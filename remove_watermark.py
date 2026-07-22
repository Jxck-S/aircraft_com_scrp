import argparse
import os
import cv2
import numpy as np
import sys
import glob
from pathlib import Path

# Constants
LAMA_MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
LAMA_MODEL_PATH = "lama_fp32.onnx"

def download_lama_model():
    """
    Downloads the LaMa ONNX model if not present.
    """
    if os.path.exists(LAMA_MODEL_PATH):
        return True
    
    # We need requests for downloading
    try:
        from curl_cffi import requests
    except ImportError:
        import requests 
        
    print(f"Downloading LaMa model from {LAMA_MODEL_URL}...")
    try:
        # Use simple requests or curl_cffi if available
        if 'curl_cffi' in sys.modules:
             response = requests.get(LAMA_MODEL_URL, stream=True, impersonate="chrome")
        else:
             response = requests.get(LAMA_MODEL_URL, stream=True)
             
        response.raise_for_status()
        with open(LAMA_MODEL_PATH, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Model downloaded successfully.")
        return True
    except Exception as e:
        print(f"Failed to download model: {e}")
        return False

def detect_watermark_corner(image_path):
    """
    Detects which corner is likely to have a watermark based on edge density, entropy, and brightness.
    Returns: 'top-left', 'top-right', 'bottom-left', 'bottom-right', or None
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
            
        h, w = img.shape[:2]
        cx, cy = int(w * 0.3), int(h * 0.3)
        
        corners = {
            'top-left': img[0:cy, 0:cx],
            'top-right': img[0:cy, w-cx:w],
            'bottom-left': img[h-cy:h, 0:cx],
            'bottom-right': img[h-cy:h, w-cx:w]
        }
        
        max_score = 0
        best_corner = None
        
        print(f"Analyzing {os.path.basename(image_path)}...")
        for name, corner_img in corners.items():
            gray = cv2.cvtColor(corner_img, cv2.COLOR_BGR2GRAY)
            
            # 1. Edge Density
            edges = cv2.Canny(gray, 50, 150)
            edge_score = np.mean(edges)
            
            # 2. Entropy (texture complexity)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = hist / hist.sum() # Normalize
            entropy = -np.sum(hist * np.log2(hist + 1e-7))
            
            # 3. Brightness / White Pixel Density
            # Watermarks are often white text (intensity > 200)
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
            bright_score = np.mean(thresh) # 0-255 range avg
            
            # Combined score (weighted)
            # Edge (0.5), Entropy (5.0), Brightness (0.5)
            score = (edge_score * 0.5) + (entropy * 5.0) + (bright_score * 0.5)
            
            # Positional Bias: Watermarks are rarely in top corners (sky/clouds).
            # Bias towards bottom corners.
            if 'bottom' in name:
                score *= 1.2
                
            print(f"  {name:12}: {score:6.2f} (Edge:{edge_score:5.1f}, Ent:{entropy:4.2f}, Br:{bright_score:5.1f})")
            
            if score > max_score:
                max_score = score
                best_corner = name
                
        return best_corner
    except Exception as e:
        print(f"Error detecting watermark: {e}")
        return None

def remove_watermark_lama(image_path, corner, output_path=None):
    """
    Removes watermark using LaMa deep learning model via OpenCV DNN.
    STRICT MODE: Requires 'onnxruntime' installed.
    """
    try:
        import onnxruntime as ort
    except ImportError as e:
        print(f"ERROR: Failed to import 'onnxruntime': {e}")
        print(f"Skipping watermark removal for {image_path}.")
        print("To enable AI removal, you MUST install it: pip install onnxruntime")
        return

    # Download Model
    if not download_lama_model():
        print("Model download failed. Skipping watermark removal.")
        return

    try:
        img = cv2.imread(image_path)
        if img is None:
            return
            
        h, w = img.shape[:2]
        cx, cy = int(w * 0.3), int(h * 0.3)
        
        mask = np.zeros((h, w), dtype=np.uint8)
        if corner == 'top-left':
            mask[0:cy, 0:cx] = 255
        elif corner == 'top-right':
            mask[0:cy, w-cx:w] = 255
        elif corner == 'bottom-left':
            mask[h-cy:h, 0:cx] = 255
        elif corner == 'bottom-right':
            mask[h-cy:h, w-cx:w] = 255

        # Preprocess for LaMa
        # Resize to fixed 512x512
        input_size = (512, 512)
        img_resized = cv2.resize(img, input_size)
        mask_resized = cv2.resize(mask, input_size, interpolation=cv2.INTER_NEAREST)
        
        # Prepare inputs
        img_float = img_resized.astype(np.float32) / 255.0
        img_tensor = np.transpose(img_float, (2, 0, 1)) # HWC -> CHW
        img_tensor = np.expand_dims(img_tensor, axis=0) # Batch
        
        mask_float = (mask_resized > 127).astype(np.float32)
        mask_tensor = np.expand_dims(mask_float, axis=0) # HW -> 1HW
        mask_tensor = np.expand_dims(mask_tensor, axis=0) # 1HW -> 11HW
        
        # Run Inference
        sess = ort.InferenceSession(LAMA_MODEL_PATH, providers=['CPUExecutionProvider'])
        output = sess.run(None, {'image': img_tensor, 'mask': mask_tensor})
        
        # Postprocess
        result = output[0][0] # CHW
        result = np.transpose(result, (1, 2, 0)) # HWC
        result = np.clip(result, 0, 255).astype(np.uint8)
        result = cv2.resize(result, (w, h))
        
        # Blend back
        mask_bool = mask > 0
        img[mask_bool] = result[mask_bool]
        
        save_path = output_path or image_path
        output_parent = os.path.dirname(save_path)
        if output_parent and not os.path.exists(output_parent):
            os.makedirs(output_parent, exist_ok=True)

        cv2.imwrite(save_path, img)
        print(f"Watermark removed (LaMa AI) from {image_path} -> {save_path} ({corner})")
        
    except Exception as e:
        print(f"Error extracting with LaMa ({e}). Skipping.")

def resolve_output_path(input_root: Path, source_file: Path, output_arg: str | None) -> Path:
    if not output_arg:
        return source_file

    output_path = Path(output_arg)
    supported_ext = {".jpg", ".jpeg", ".png", ".webp"}

    if input_root.is_file():
        if output_path.suffix.lower() in supported_ext:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            return output_path
        output_path.mkdir(parents=True, exist_ok=True)
        return output_path / source_file.name

    rel = source_file.relative_to(input_root)
    final_path = output_path / rel
    final_path.parent.mkdir(parents=True, exist_ok=True)
    return final_path


def main():
    parser = argparse.ArgumentParser(description='Remove watermarks from images using AI (LaMa).')
    parser.add_argument('path', help='Path to an image file or a directory of images')
    parser.add_argument('--output', '-o', help='Optional output file/folder. If omitted, edits in place.')
    parser.add_argument('--force-corner', choices=['top-left', 'top-right', 'bottom-left', 'bottom-right'], help='Force a specific corner for all images')
    
    args = parser.parse_args()
    
    input_path = Path(args.path)
    files = []
    if input_path.is_file():
        files.append(input_path)
    elif input_path.is_dir():
        # Recursive glob for images
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp']
        for ext in extensions:
            files.extend(Path(p) for p in glob.glob(os.path.join(str(input_path), '**', ext), recursive=True))
    else:
        print(f"Error: Path not found: {input_path}")
        sys.exit(1)
        
    print(f"Found {len(files)} images to process.")
    
    for f in files:
        f_str = str(f)
        if args.force_corner:
            corner = args.force_corner
            print(f"Processing {f.name} (Forced: {corner})...")
        else:
            corner = detect_watermark_corner(f_str)
            
        if corner:
            output_path = resolve_output_path(input_path, f, args.output)
            remove_watermark_lama(f_str, corner, str(output_path))
        else:
            print(f"Skipping {f.name} (No watermark detected)")

if __name__ == "__main__":
    main()
