# -*- coding: utf-8 -*-
"""
Created on Tue May 19 21:55:16 2026

@author: jeffi
"""

import cv2
import easyocr
import matplotlib.pyplot as plt

# 1. Load the Image
image_path = r"C:\Users\jeffi\Downloads\Mercedes-Benz-GLE-450-AMG-Coupe-2016-1-web.jpg"
img = cv2.imread(image_path)

if img is None:
    print("❌ Error: Could not load the image.")
    exit()

final_display = img.copy()
cropped_plate = None

# 2. Run EasyOCR
print("⏳ AI is scanning the image...")
reader = easyocr.Reader(['en'])
results = reader.readtext(img)

detected_plate = ""

for (bbox, text, prob) in results:
    clean_text = text.replace(" ", "").upper()
    
    if len(clean_text) >= 4 and any(char.isdigit() for char in clean_text):
        detected_plate = text
        
        # Get coordinates for drawing the box
        top_left = tuple(map(int, bbox[0]))
        bottom_right = tuple(map(int, bbox[2]))
        cv2.rectangle(final_display, top_left, bottom_right, (0, 255, 0), 3)
        
        # --- NEW CODE FOR ZOOMED SECTION ---
        # Slice the numpy image array using coordinates: img[ymin:ymax, xmin:xmax]
        xmin, ymin = int(bbox[0][0]), int(bbox[0][1])
        xmax, ymax = int(bbox[2][0]), int(bbox[2][1])
        cropped_plate = img[ymin:ymax, xmin:xmax]
        # -----------------------------------
        break

print(f"\n🎯 DETECTED TEXT: {detected_plate.strip().upper()}")

# 3. Display Both Using Matplotlib
plt.figure(figsize=(12, 6))

# Subplot 1: Full Car
plt.subplot(1, 2, 1)
plt.title("AI Identification Result")
plt.imshow(cv2.cvtColor(final_display, cv2.COLOR_BGR2RGB))
plt.axis('off')

# Subplot 2: Zoomed Plate (If found)
if cropped_plate is not None:
    plt.subplot(1, 2, 2)
    plt.title("Zoomed Plate Segment")
    plt.imshow(cv2.cvtColor(cropped_plate, cv2.COLOR_BGR2RGB))
    plt.axis('off')

plt.show()
