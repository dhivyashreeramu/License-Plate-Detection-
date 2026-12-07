# WORKSHOP - 5:  License Plate Detection and Blurring using OpenCV and Haar Cascade Classifier

### NAME: DHIVYASHREE R

### Register Number: 212225040077

## Aim

To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, detect the vehicle number plate, draw a bounding box around the detected plate, and blur the license plate to protect privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

## Software Used

- Python 3.7 or above
- OpenCV (opencv-python)
- NumPy
- Matplotlib
- Jupyter Notebook (Anaconda)
- Haar Cascade Classifier

## Algorithm

1. Import the necessary libraries such as OpenCV and Matplotlib.
2. Read the input vehicle image.
3. Load the Haar Cascade classifier for number plate detection.
4. Create copies of the original image for detection and blurring.
5. Convert the original image into grayscale.
6. Select the lower portion of the image to reduce unwanted detections.
7. Detect number plates using the `detectMultiScale()` function.
8. Filter detected regions based on their width-to-height ratio.
9. Draw a green rectangle around the detected number plate.
10. Crop the detected number plate region using NumPy slicing.
11. Apply Gaussian Blur to the cropped number plate.
12. Replace the original plate region with the blurred region.
13. Convert BGR images into RGB format.
14. Display the original, detected, and blurred images using Matplotlib.

## Program

```python
import cv2
import matplotlib.pyplot as plt

# Read image
img = cv2.imread("car .png")

# Check image
if img is None:
    print("Image not found!")

else:

    # Load number plate cascade
    plate_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_russian_plate_number.xml"
    )

    # Check cascade
    if plate_cascade.empty():
        print("Cascade file not found!")

    else:

        # Create copies
        detected_img = img.copy()
        blurred_img = img.copy()

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Search in lower part of image
        h, w = gray.shape
        start_y = int(h * 0.60)
        roi_gray = gray[start_y:, :]

        # Detect number plate
        plates = plate_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.05,
            minNeighbors=8,
            minSize=(60, 20)
        )

        # Draw and blur only number plate
        for (x, y, pw, ph) in plates:

            ratio = pw / ph

            if 2.0 <= ratio <= 5.5:

                y = y + start_y

                # Draw green rectangle
                cv2.rectangle(
                    detected_img,
                    (x, y),
                    (x + pw, y + ph),
                    (0, 255, 0),
                    3
                )

                # Select number plate region
                roi = blurred_img[y:y+ph, x:x+pw]

                # Apply Gaussian Blur
                blurred_roi = cv2.GaussianBlur(
                    roi, (31, 31), 0
                )

                blurred_img[y:y+ph, x:x+pw] = blurred_roi

        # Convert BGR to RGB
        original = cv2.cvtColor(
            img, cv2.COLOR_BGR2RGB
        )

        detected = cv2.cvtColor(
            detected_img, cv2.COLOR_BGR2RGB
        )

        blurred = cv2.cvtColor(
            blurred_img, cv2.COLOR_BGR2RGB
        )

        # Display three images
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.imshow(original)
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(detected)
        plt.title("Number Plate Detected")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(blurred)
        plt.title("Number Plate Blurred")
        plt.axis("off")

        plt.tight_layout()
        plt.show()
```

## Output

<img width="1489" height="340" alt="image" src="https://github.com/user-attachments/assets/6b85f041-a06b-48ac-936e-85f23223d88a" />

## Result
The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.
