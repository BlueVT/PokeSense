import cv2
import os
import time
from datetime import datetime

# === Configuration ===
DATASET_DIR = "pokemon_dataset"
LABELS = ["pokemon", "trainer", "energy"]
SAMPLES_PER_CLASS = 200  # number of images per category
FRAME_SKIP = 3  # saves one image every N frames for variety

# === Setup folders ===
for label in LABELS:
    os.makedirs(os.path.join(DATASET_DIR, label), exist_ok=True)

def collect_card_data(card_label, num_samples=SAMPLES_PER_CLASS):
    print(f"\n Collecting data for: '{card_label}'")
    print("Press 'q' to quit early, 's' to skip label, 'p' to pause, 'r' to resume.\n")

    cap = cv2.VideoCapture(0)
    sample_count = 0
    frame_count = 0
    paused = False  # Track pause state

    while sample_count < num_samples:
        ret, frame = cap.read()
        if not ret:
            print(" Camera not found or failed to capture frame.")
            break

        frame = cv2.flip(frame, 1)  # Mirror for easier positioning
        frame_count += 1

        # Display status
        status_text = f"Label: {card_label} ({sample_count}/{num_samples})"
        if paused:
            status_text += " [PAUSED]"
        cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Card Data Collection", frame)

        # Keyboard control
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print(" Quit early.")
            break
        elif key == ord('s'):
            print(" Skipped this label.")
            cap.release()
            cv2.destroyAllWindows()
            return "skipped"
        elif key == ord('p'):
            paused = True
            print(" Paused. Press 'r' to resume.")
        elif key == ord('r'):
            paused = False
            print("Resumed collection.")

        # Only save frames if not paused
        if not paused and frame_count % FRAME_SKIP == 0:
            filename = f"{card_label}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
            filepath = os.path.join(DATASET_DIR, card_label, filename)
            cv2.imwrite(filepath, frame)
            sample_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Collected {sample_count} samples for '{card_label}'.")
    return "done"

# === Main Collection Loop ===
for label in LABELS:
    input(f"\n⚙️ Press Enter to start collecting for '{label}' (or Ctrl+C to stop the program)...\n")
    result = collect_card_data(label)
    if result == "skipped":
        print(f"Moving on from '{label}' to next label.\n")
        continue
    print(f"Finished '{label}'. Waiting before next label...\n")
    time.sleep(2)
