import cv2
import numpy as np
import joblib
from skimage.feature import hog, local_binary_pattern

model = joblib.load('model.pkl')
class_labels = ["cardboard", "glass", "metal", "paper", "plastic"]
IMG_SIZE = 128  # match training input size

# LBP params
radius = 1
n_points = 8 * radius

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 5000:
            x, y, w, h = cv2.boundingRect(cnt)
            roi = frame[y:y+h, x:x+w]

            if roi.size > 0:
                img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
                grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                # Extract HOG features
                hog_features, _ = hog(
                    grey,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys",
                    visualize=True
                )

                # Extract LBP features
                lbp = local_binary_pattern(grey, n_points, radius, method="uniform")
                hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
                hist = hist.astype("float")
                hist /= (hist.sum() + 1e-7)

                # Specular highlight for metal class
                specular_feature = np.array([0])
                # You don't know category yet here, so skip or detect differently if needed

                # Combine features
                combined_features = np.hstack([hog_features, hist, specular_feature]).reshape(1, -1)

                # Predict label from feature vector
                predictions = model.predict_proba(combined_features) if hasattr(model, "predict_proba") else model.predict(combined_features)
                if hasattr(model, "predict_proba"):
                    class_index = np.argmax(predictions[0])
                    confidence = np.max(predictions[0])
                else:
                    class_index = predictions[0]
                    confidence = None   # no confidence score

                label = class_labels[class_index]
                if confidence is not None:
                    label = f"{label} ({confidence*100:.1f}%)"

                # Draw bounding box and label
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("TrashNet Object Detection + Classification", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
