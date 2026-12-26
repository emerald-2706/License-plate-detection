# -*- coding: utf-8 -*-
"""
Created on Tue May 19 21:39:25 2026

@author: jeffi
"""

import cv2
import easyocr
import matplotlib.pyplot as plt
import numpy as np

# Load and preprocess image
image_path = r"C:\Users\jeffi\License plate detection\sample images\Mercedes-GLE-450-AMG.jpg"
img = cv2.imread(image_path)

if img is None:
    print("❌ Error: Could not load the image.")
    exit()

# Resize image
img_resized = cv2.resize(img, (800, 600)) # Slightly higher res helps find smaller plates
gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

# Bilateral filter to smooth out track texture but keep edges sharp
gray_filtered = cv2.bilateralFilter(gray, 13, 15, 15)

# Tweak Canny thresholds to focus on sharp text edges on the car bumper
edges = cv2.Canny(gray_filtered, 100, 200)

# Find contours
contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)[:50] # Check top 50 instead of 30

location = None

for contour in contours:
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    
    # Check if it has 4 vertices
    if len(approx) == 4:
        # Get bounding box coordinates to calculate aspect ratio
        x, y, w, h = cv2.boundingRect(approx)
        aspect_ratio = float(w) / h
        
        # A license plate is a wide rectangle. 
        # Aspect ratio typically falls between 2.5 and 5.5
        if 2.2 <= aspect_ratio <= 5.5 and w > 40: 
            location = approx
            break

if location is None:
    print("⚠️ Direct plate contour not found. Defaulting to localized bumper scan...")
    # Fallback: If no perfect rectangle matches, crop the lower-middle zone (where front bumpers usually are)
    h_orig, w_orig = gray.shape
    location = np.array([[[int(w_orig*0.3), int(h_orig*0.65)]], 
                         [[int(w_orig*0.7), int(h_orig*0.65)]], 
                         [[int(w_orig*0.7), int(h_orig*0.85)]], 
                         [[int(w_orig*0.3), int(h_orig*0.85)]]])

# Masking & Cropping
mask = np.zeros(gray.shape, np.uint8)
cv2.drawContours(mask, [location], 0, 255, -1)
cropped_plate = cv2.bitwise_and(img_resized, img_resized, mask=mask)

(x, y) = np.where(mask == 255)
(topx, topy) = (np.min(x), np.min(y))
(bottomx, bottomy) = (np.max(x), np.max(y))
cropped_plate = gray[topx:bottomx+1, topy:bottomy+1]

# OCR Step
print("⏳ Initializing EasyOCR and reading text...")
reader = easyocr.Reader(['en'])
result = reader.readtext(cropped_plate)

extracted_text = ""
for res in result:
    extracted_text += res[1] + " "

print("\n" + "="*40)
print(f"🎯 DETECTED LICENSE PLATE TEXT: {extracted_text.strip().upper()}")
print("="*40)

# Display using Matplotlib to prevent Headless GUI crash
final_display = img_resized.copy()
cv2.drawContours(final_display, [location], -1, (0, 255, 0), 3)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Cropped Segment")
plt.imshow(cropped_plate, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Final Result Area")
plt.imshow(cv2.cvtColor(final_display, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()
