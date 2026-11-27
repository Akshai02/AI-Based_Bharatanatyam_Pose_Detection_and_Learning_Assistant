import os

#base_path = r"C:\Users\Girija\OneDrive\Documents\DL_March\Deep_learning_project\Dataset\balanced_images"
base_path=r"C:\Users\Girija\PycharmProjects\Practise EDA\Deep_learning_pose\Dataset\Balanced_images"

classes = [
    "Krishna",
    "Nataraja",
    "Parvati",
    "Saraswati"
]

print("SESSION DISTRIBUTION")
print("=" * 50)

for class_name in classes:

    folder = os.path.join(
        base_path,
        class_name
    )

    print("\n", class_name)

    for session in ["session1", "session2", "session3"]:

        count = sum(
            1
            for file in os.listdir(folder)
            if session in file.lower()
            and file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        )

        print(session, ":", count)