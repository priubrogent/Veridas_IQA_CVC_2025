import os
import cv2
import numpy as np
from skimage import filters
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def extract_features(image_path):
    """
    Extracts nine features from the image at the given path using Sobel, Roberts, and Laplacian filters.
    Returns a list: [sobel_var, sobel_mean, sobel_max,
                    roberts_var, roberts_mean, roberts_max,
                    laplacian_var, laplacian_mean, laplacian_max]
    """
    # Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Apply edge detectors
    sobel_edges = filters.sobel(img)
    roberts_edges = filters.roberts(img)
    laplacian_edges = cv2.Laplacian(img, cv2.CV_64F)

    # Compute features for each filtered image
    features = []
    for arr in (sobel_edges, roberts_edges, laplacian_edges):
        features.append(arr.var())
        features.append(arr.mean())
        features.append(arr.max())

    return features


def load_dataset(base_dir):
    """
    Walks through subfolders of base_dir, extracts features for each image,
    and returns feature matrix X and label vector y.
    Assumes each subfolder name is the class label.
    """
    X, y = [], []
    # Iterate over each class folder
    for label in sorted(os.listdir(base_dir)):
        class_dir = os.path.join(base_dir, label)
        if not os.path.isdir(class_dir):
            continue
        # Iterate over images in the class folder
        for fname in os.listdir(class_dir):
            path = os.path.join(class_dir, fname)
            try:
                feats = extract_features(path)
                X.append(feats)
                y.append(label)
            except Exception as e:
                print(f"Warning: skipping {path}: {e}")

    return np.array(X), np.array(y)


def main():
    # Base directory containing "no_blurriness", "low_blurriness", etc.
    base_dir = './blurriness'

    # Load data
    X, y = load_dataset(base_dir)
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features each.")

    # Encode string labels to integers
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    print("Classes:", list(le.classes_))

    # Split into train/test (70/30) with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.3, stratify=y_enc, random_state=42
    )
    print(f"Training on {X_train.shape[0]} samples, testing on {X_test.shape[0]} samples.")

    # Initialize and train SVM
    clf = SVC(kernel='rbf', C=1, gamma=0.1)
    clf.fit(X_train, y_train)

    # Predict on test set
    y_pred = clf.predict(X_test)

    # Evaluation
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


if __name__ == '__main__':
    main()
