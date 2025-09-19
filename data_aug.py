import cv2
import os
import numpy as np

base_dir = "dataset"
categories = ["cardboard", "glass", "metal", "paper", "plastic"]

# Function to apply augmentations
def augment_image(img):
    aug_images = []

    # Flip horizontally
    aug_images.append(cv2.flip(img, 1))

    # Rotate 15 degrees clockwise and counter-clockwise
    h, w = img.shape[:2]
    M1 = cv2.getRotationMatrix2D((w//2, h//2), 15, 1)
    M2 = cv2.getRotationMatrix2D((w//2, h//2), -15, 1)
    aug_images.append(cv2.warpAffine(img, M1, (w, h)))
    aug_images.append(cv2.warpAffine(img, M2, (w, h)))

    # Brightness adjustment
    brighter = cv2.convertScaleAbs(img, alpha=1.2, beta=30)  # brighter
    darker = cv2.convertScaleAbs(img, alpha=0.8, beta=-30)   # darker
    aug_images.extend([brighter, darker])

    # Zoom (crop + resize)
    crop = img[10:h-10, 10:w-10]  # crop inside
    zoom = cv2.resize(crop, (w, h))
    aug_images.append(zoom)

    return aug_images


for category in categories:
    folder = os.path.join(base_dir, category)
    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)
        img = cv2.imread(file_path)
        if img is None:
            continue

        # Apply augmentations
        augmented_images = augment_image(img)

        # Save augmented images
        for idx, aug in enumerate(augmented_images):
            new_filename = f"{os.path.splitext(file)[0]}_aug{idx}.jpg"
            save_path = os.path.join(folder, new_filename)
            cv2.imwrite(save_path, aug)

print("✅ Data augmentation completed! Extra images saved in dataset folders.")
