
from pathlib import Path
import time

import cv2
import numpy as np
import mss
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCREENSHOT_PATH = PROJECT_ROOT / "sample_images" / "test.png"

CHANGE_THRESHOLD = 0.04

previous_frame = None

with mss.mss() as sct:
    monitor = sct.monitors[1]

    print("Monitoring screen... Press Ctrl+C to stop.")

    try:
        while True:
            screenshot = sct.grab(monitor)

            image = Image.frombytes(
                "RGB",
                screenshot.size,
                screenshot.rgb
            )

            image.save(SCREENSHOT_PATH)

            # Convert screenshot into a grayscale frame
            current_frame = np.array(image)
            current_frame = cv2.cvtColor(
                current_frame,
                cv2.COLOR_RGB2GRAY
            )

            if previous_frame is not None:

                # Compare the current frame with the previous frame
                difference = cv2.absdiff(
                    previous_frame,
                    current_frame
                )

                # Identify pixels that changed significantly
                _, thresholded = cv2.threshold(
                    difference,
                    25,
                    255,
                    cv2.THRESH_BINARY
                )

                changed_pixels = cv2.countNonZero(thresholded)

                total_pixels = current_frame.shape[0] * current_frame.shape[1]

                change_ratio = changed_pixels / total_pixels

                if change_ratio > CHANGE_THRESHOLD:
                    print(f"Scene changed: {change_ratio:.1%}")

            previous_frame = current_frame.copy()

            time.sleep(1)

    except KeyboardInterrupt:
        print("Screen monitoring stopped.")
