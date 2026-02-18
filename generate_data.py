import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Telugu Vowels (Achulu)
TELUGU_VOWELS = [
    '\u0C05', '\u0C06', '\u0C07', '\u0C08', '\u0C09', '\u0C0A', '\u0C0B', 
    '\u0C0E', '\u0C0F', '\u0C10', '\u0C12', '\u0C13', '\u0C14'
]

def generate_synthetic_data(output_dir='dataset', num_per_char=50):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Try common Windows Telugu fonts
    fonts = ["Nirmala.ttf", "Gautami.ttf", "Vani.ttf", "arial.ttf"]
    font_path = None
    for f in fonts:
        p = os.path.join("C:/Windows/Fonts", f)
        if os.path.exists(p):
            font_path = p
            break
            
    if not font_path:
        print("No Telugu font found in C:/Windows/Fonts. Using default (might not render correctly).")

    for idx, char in enumerate(TELUGU_VOWELS):
        char_dir = os.path.join(output_dir, str(idx))
        os.makedirs(char_dir, exist_ok=True)
        
        for i in range(num_per_char):
            # Create a white image
            img = Image.new('L', (64, 64), color=255)
            draw = ImageDraw.Draw(img)
            
            try:
                font = ImageFont.truetype(font_path, 40) if font_path else ImageFont.load_default()
                # Draw character with slight random offset/rotation
                draw.text((10, 5), char, font=font, fill=0)
            except:
                draw.text((10, 5), f"T{idx}", fill=0) # Fallback
                
            # Convert to numpy and add some noise/transformations
            img_np = np.array(img)
            # Random rotation
            rows, cols = img_np.shape
            M = cv2.getRotationMatrix2D((cols/2, rows/2), np.random.randint(-10, 10), 1)
            img_np = cv2.warpAffine(img_np, M, (cols, rows), borderValue=255)
            
            cv2.imwrite(os.path.join(char_dir, f"{i}.png"), img_np)
            
    print(f"Generated {len(TELUGU_VOWELS) * num_per_char} images in {output_dir}")

if __name__ == "__main__":
    generate_synthetic_data()
