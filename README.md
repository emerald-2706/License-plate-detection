# Automatic License Plate Recognition (ALPR) with Python

A computer vision project demonstrating two distinct approaches to detecting and reading vehicle license plates from images using **OpenCV** and **EasyOCR**.

## Repository Structure

*   `detect_plate_direct_ai.py` — **Direct AI Approach:** Uses EasyOCR to scan the full image directly, filters detected text blocks for license plate patterns, highlights the plate, and displays a zoomed-in crop.
*   `detect_plate_opencv_pipeline.py` — **Classic CV + OCR Approach:** Uses OpenCV preprocessing (grayscale conversion, bilateral filtering, Canny edge detection, and contour geometry filtering) to isolate the license plate region before running EasyOCR on the cropped segment.
*   `sample_images/` — *(Optional)* Folder for test car images.

## Approach Comparison

| Feature | Direct AI (`detect_plate_direct_ai.py`) | Classic CV (`detect_plate_opencv_pipeline.py`) |
| :--- | :--- | :--- |
| **Detection Method** | EasyOCR deep-learning text detection | OpenCV Canny edges & rectangular contour filtering |
| **Best For** | Clean, varied angles or complex backgrounds | Controlled lighting & clearly framed rectangular plates |
| **Speed / Compute** | Slower on CPU (scans full image) | Faster preprocessing before OCR |
| **Fallback Handling** | Heuristic text filtering (length + digits) | Defaults to a lower-middle bumper crop if no contour matches |

## Prerequisites

Install the required Python libraries:

```bash
pip install opencv-python easyocr matplotlib numpy
