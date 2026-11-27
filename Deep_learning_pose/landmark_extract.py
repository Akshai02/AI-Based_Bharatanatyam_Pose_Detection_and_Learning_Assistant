
import os
import cv2
import mediapipe as mp
import pandas as pd

# =========================================================
# 1. MEDIAPIPE 0.10.9 SETUP
# =========================================================

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# =========================================================
# 2. DATASET PATHS
# =========================================================

# DATASET_PATH = (
#     r"C:\Users\Girija\OneDrive\Documents\DL_March"
#     r"\Deep_learning_project\Dataset\balanced_images"
# )
DATASET_PATH=r"C:\Users\Girija\PycharmProjects\Practise EDA\Deep_learning_pose\Dataset\Balanced_images"

# OUTPUT_CSV = (
#     r"C:\Users\Girija\OneDrive\Documents\DL_March"
#     r"\Deep_learning_project\pose_landmarks.csv"
# )
OUTPUT_CSV=r"C:\Users\Girija\PycharmProjects\Practise EDA\Deep_learning_pose\pose_landmarks.csv"


# =========================================================
# 3. CREATE FEATURE NAMES
# =========================================================

feature_names = []

for i in range(33):
    feature_names.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}",
        f"visibility{i}"
    ])

# =========================================================
# 4. INITIALIZE STORAGE AND COUNTERS
# =========================================================

data = []
failed_images = []

successful = 0
failed = 0

# Check that the dataset directory exists
if not os.path.isdir(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_PATH}"
    )

# =========================================================
# 5. EXTRACT LANDMARKS FROM ALL CLASS IMAGES
# =========================================================

with mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5
) as pose:

    for class_name in sorted(os.listdir(DATASET_PATH)):

        class_path = os.path.join(
            DATASET_PATH,
            class_name
        )

        # Skip files and process only class directories
        if not os.path.isdir(class_path):
            continue

        print("\nProcessing class:", class_name)

        image_files = sorted([
            f for f in os.listdir(class_path)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ])

        class_success = 0
        class_failed = 0

        for image_name in image_files:

            image_path = os.path.join(
                class_path,
                image_name
            )

            try:
                # -----------------------------------------
                # Read image using OpenCV
                # -----------------------------------------

                image = cv2.imread(image_path)

                if image is None:
                    raise ValueError(
                        "Unable to read image"
                    )

                # -----------------------------------------
                # Convert BGR to RGB
                # MediaPipe Pose expects RGB input
                # -----------------------------------------

                image_rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                # -----------------------------------------
                # Detect pose landmarks
                # -----------------------------------------

                results = pose.process(image_rgb)

                # -----------------------------------------
                # Check whether pose was detected
                # -----------------------------------------

                if results.pose_landmarks is not None:

                    landmarks = (
                        results.pose_landmarks.landmark
                    )

                    # Create one row per image
                    row = {
                        "class": class_name,
                        "image": image_name
                    }

                    # Extract x, y, z and visibility
                    for i, landmark in enumerate(landmarks):

                        row[f"x{i}"] = landmark.x
                        row[f"y{i}"] = landmark.y
                        row[f"z{i}"] = landmark.z
                        row[f"visibility{i}"] = (
                            landmark.visibility
                        )

                    data.append(row)

                    successful += 1
                    class_success += 1

                else:
                    # No pose detected
                    failed += 1
                    class_failed += 1

                    failed_images.append({
                        "class": class_name,
                        "image": image_name,
                        "reason": "No pose detected"
                    })

            except Exception as e:

                print(
                    "Error:",
                    class_name,
                    image_name,
                    str(e)
                )

                failed += 1
                class_failed += 1

                failed_images.append({
                    "class": class_name,
                    "image": image_name,
                    "reason": str(e)
                })

        # ---------------------------------------------
        # Print class-wise extraction summary
        # ---------------------------------------------

        print("Successful:", class_success)
        print("Failed:", class_failed)
        print("Total images:", len(image_files))

# =========================================================
# 6. CREATE DATAFRAME
# =========================================================

columns = ["class", "image"] + feature_names

df = pd.DataFrame(data, columns=columns)

# =========================================================
# 7. SAVE CSV FILE
# =========================================================

df.to_csv(
    OUTPUT_CSV,
    index=False
)

# =========================================================
# 8. DISPLAY FAILED IMAGES
# =========================================================

print("\n========== FAILED IMAGES ==========")

if failed_images:
    for item in failed_images:
        print(
            item["class"],
            "->",
            item["image"],
            "| Reason:",
            item["reason"]
        )
else:
    print("No failed images.")

# =========================================================
# 9. FINAL SUMMARY
# =========================================================

print("\n===================================")
print("LANDMARK EXTRACTION COMPLETED")
print("===================================")

print("Successful images:", successful)
print("Failed images:", failed)
print("Total processed:", successful + failed)

print("CSV shape:", df.shape)

print("Expected feature columns:", len(feature_names))
print("Actual CSV columns:", len(df.columns))

print("\nCSV saved to:")
print(OUTPUT_CSV)

print("\nFirst five rows:")
print(df.head())
