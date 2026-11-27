
import os

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from google.protobuf import symbol_database, message_factory

if not hasattr(symbol_database.SymbolDatabase, "GetPrototype"):
    def get_prototype(self, descriptor):
        return message_factory.GetMessageClass(descriptor)

    symbol_database.SymbolDatabase.GetPrototype = get_prototype

if not hasattr(message_factory.MessageFactory, "GetPrototype"):
    def get_factory_prototype(self, descriptor):
        return message_factory.GetMessageClass(descriptor)

    message_factory.MessageFactory.GetPrototype = get_factory_prototype

import mediapipe as mp

import tensorflow as tf
import cv2
import numpy as np
import pandas as pd
import joblib
import time
from collections import deque

# =========================================================
# 1. LOAD MODEL AND PREPROCESSING ARTIFACTS
# =========================================================

# BASE_DIR = (
#     r"C:\Users\Girija\OneDrive\Documents\DL_March"
#     r"\Deep_learning_project"
# )
BASE_DIR=r"C:\Users\Girija\PycharmProjects\Practise EDA\Deep_learning_pose"
ann = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "model_deity_poses1.h5")
)

scaler = joblib.load(
    os.path.join(BASE_DIR, "scaler_deity_poses1.pkl")
)


label_encoder = joblib.load(
    os.path.join(BASE_DIR, "encode_deity_poses1.pkl")
)

print("\nClasses recognized by the model:")

for index, class_name in enumerate(label_encoder.classes_):
    print(index, "=", class_name)

# =========================================================
# 2. INITIALIZE MEDIAPIPE 0.10.9
# =========================================================

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print("\nMediaPipe Pose initialized successfully.")

# =========================================================
# 3. PREDICTION SETTINGS
# =========================================================

confidence_threshold = 0.70
margin_threshold = 0.15

prediction_history = deque(maxlen=7)

# =========================================================
# 4. GUIDED PRACTICE SETTINGS
# =========================================================

target_poses = {
    ord('1'): "Krishna",
    ord('2'): "Nataraja",
    ord('3'): "Parvati",
    ord('4'): "Saraswati"
}

target_pose = None

required_hold_time = 20.0

pose_match_start_time = None

practice_completed = False

# =========================================================
# 4. OPEN WEBCAM
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    pose.close()
    raise RuntimeError("Could not open webcam.")

print("Webcam opened successfully.")
print("Press Q to quit.")

# =========================================================
# 5. REAL-TIME PREDICTION LOOP
# =========================================================

try:
    while True:

        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Mirror the webcam
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Detect pose using MediaPipe Solutions API
        results = pose.process(rgb_frame)

        display_text = "No pose detected"
        text_color = (0, 0, 255)
        remaining_time=required_hold_time

        if results.pose_landmarks:

            # Draw the detected pose skeleton
            mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            # Extract 33 landmarks and 4 features per landmark
            features = []

            for landmark in results.pose_landmarks.landmark:

                features.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z,
                    landmark.visibility
                ])

            # Verify the expected 132 features
            if len(features) == 132:

                # features = np.asarray(
                #     features,
                #     dtype=np.float32
                # ).reshape(1, -1)
                feature_names=scaler.feature_names_in_
                features_df=pd.DataFrame([features],columns=feature_names)

                # Apply the same scaler used during training
                features_scaled = scaler.transform(features_df)

                # Predict class probabilities
                probabilities = ann.predict(
                    features_scaled,
                    verbose=0
                )[0]

                # Identify the top two predictions
                sorted_indices = np.argsort(probabilities)[::-1]

                top_index = sorted_indices[0]
                second_index = sorted_indices[1]

                top_probability = probabilities[top_index]
                second_probability = probabilities[second_index]

                # Calculate probability margin
                probability_margin = (
                    top_probability - second_probability
                )

                # Accept only sufficiently confident predictions
                is_known_pose = (
                    top_probability >= confidence_threshold
                    and probability_margin >= margin_threshold
                )

                if is_known_pose:
                    prediction_history.append(int(top_index))
                else:
                    prediction_history.clear()
                    pose_match_start_time=None
                    practice_completed=False

                # Smooth predictions over recent frames
                if prediction_history:

                    smoothed_index = max(
                        set(prediction_history),
                        key=prediction_history.count
                    )

                    predicted_class = (
                        label_encoder.inverse_transform(
                            [smoothed_index]
                        )[0]
                    )

                    confidence = probabilities[smoothed_index]
                    # =========================================
                    # TARGET POSE MATCHING
                    # =========================================

                    if target_pose is not None:

                        if predicted_class == target_pose:

                            display_text = "Target Pose Recognized"
                            text_color = (0, 255, 0)

                            # Start timer when target pose is recognized
                            if pose_match_start_time is None:
                                pose_match_start_time = time.perf_counter()

                            # Calculate how long the pose has been recognized
                            elapsed_time = (
                                    time.perf_counter() - pose_match_start_time
                            )

                            remaining_time = max(
                                0,
                                required_hold_time - elapsed_time
                            )

                            # Check practice completion
                            if elapsed_time >= required_hold_time:
                                practice_completed = True
                                display_text = "Practice Completed!"
                            else:
                                display_text="Target Pose Recognized"

                        else:

                            display_text = "Try the Selected Pose"
                            text_color = (0, 165, 255)

                            # Reset timer when another pose is recognized
                            pose_match_start_time = None
                            practice_completed = False

                    else:

                        # Normal prediction when no target is selected
                        display_text = (
                            f"{predicted_class}: {confidence * 100:.1f}%"
                        )

                        text_color = (34, 200, 220)

                    # display_text = (
                    #     f"{predicted_class}: "
                    #     f"{confidence * 100:.1f}%"
                    # )
                    #
                    # text_color = (34, 200, 220)

                else:
                    display_text = "Unknown Pose"
                    text_color = (0, 0, 255)
                    pose_match_start_time=None
                    practice_completed=False

                # Display top probability
                cv2.putText(
                    frame,
                    f"Top Probability: {top_probability * 100:.1f}%",
                    (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                # Display probability margin
                cv2.putText(
                    frame,
                    f"Margin: {probability_margin * 100:.1f}%",
                    (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            else:
                prediction_history.clear()
                pose_match_start_time=None
                practice_completed=False
                display_text = f"Feature Error: {len(features)}"

        else:
            prediction_history.clear()
            pose_match_start_time=None
            practice_completed=False

        # Display predicted class or status
        cv2.putText(
            frame,
            display_text,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            text_color,
            2,
            cv2.LINE_AA
        )

        # Display landmark count
        if results.pose_landmarks:
            cv2.putText(
                frame,
                "Landmarks: 33",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
        # =========================================================
        # GUIDED PRACTICE INFORMATION
        # =========================================================

        if target_pose is None:

            cv2.putText(
                frame,
                "Select Pose: 1-Krishna 2-Nataraja 3-Parvati 4-Saraswati",
                (30, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

        else:

            cv2.putText(
                frame,
                f"Target Pose: {target_pose}",
                (30, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

            if practice_completed:

                practice_status = "Well Done! Practice Completed."

            elif pose_match_start_time is not None:

                practice_status = (
                    f"Hold the pose: {remaining_time:.1f} seconds"
                )

            else:

                practice_status = "Perform the selected pose"

            cv2.putText(
                frame,
                practice_status,
                (30, 235),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0) if practice_completed else (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        # Display exit instruction
        cv2.putText(
            frame,
            "Press Q to quit",
            (30, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # Show webcam output

        cv2.imshow(
            "Deity-Associated Bharatanatyam Pose Recognition",
            frame
        )
        key=cv2.waitKey(1)&0XFF

        if key == ord("q"):
            break
        elif key in target_poses:

            target_pose = target_poses[key]

            # Reset practice progress when a new pose is selected
            pose_match_start_time = None
            practice_completed = False

            prediction_history.clear()

            print("Selected target pose:", target_pose)

finally:
    cap.release()
    cv2.destroyAllWindows()
    pose.close()

    print("\nWebcam prediction stopped.")














