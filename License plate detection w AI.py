# -*- coding: utf-8 -*-
"""
Created on Tue May 19 21:50:33 2026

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

# Setup display image
final_display = img.copy()

# 2. Let EasyOCR find the text directly on the full image
print("⏳ AI is scanning the image for license plate text...")
reader = easyocr.Reader(['en'])
results = reader.readtext(img)

detected_plate = ""

# 3. Filter the results to find the license plate format
for (bbox, text, prob) in results:
    clean_text = text.replace(" ", "").upper()
    
    # License plates usually have a mix of letters and numbers and are short strings
    # The BMW plate is "M LC 4044" -> length around 5 to 9 characters
    if len(clean_text) >= 4 and any(char.isdigit() for char in clean_text):
        detected_plate = text
        
        # Draw a green bounding box around the text AI found
        top_left = tuple(map(int, bbox[0]))
        bottom_right = tuple(map(int, bbox[2]))
        cv2.rectangle(final_display, top_left, bottom_right, (0, 255, 0), 3)
        break

print("\n" + "="*40)
print(f"🎯 DETECTED LICENSE PLATE TEXT: {detected_plate.strip().upper()}")
print("="*40)

# 4. Display the direct AI result using Matplotlib
plt.figure(figsize=(10, 7))
plt.title("AI Direct Text Detection Result")
plt.imshow(cv2.cvtColor(final_display, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()