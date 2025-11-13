import cv2
import os
import time
from datetime import datetime

# === Configuration ===
DATASET_DIR = "pokemon_dataset"
LABELS = ["pokemon", "trainer", "energy", "dice", "marker"]
SCENE_TYPES = ["clean", "overlap", "multi"]
SAMPLES_PER_CLASS = 50
FRAME_SKIP = 3

# === Folder Setup ===
for label in LABELS:
    for scene in SCENE_TYPES:
        os.makedirs(os.path.join(DATASET_DIR, label, scene), exist_ok=True)

def preview_scene(label, current_scene):
    """Show camera feed before data collection, displaying scene type"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("⚠️ Camera not found.")
        return
    print(f"\n📸 Preview for '{label}' | Scene: {current_scene}. Press 'c' to continue...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Frame capture failed.")
            break
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Preview: {label.upper()} | Scene: {current_scene.upper()}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, "Arrange objects and press 'c' to start collecting", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("📹 Preview", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            break
    cap.release()
    cv2.destroyAllWindows()

def collect_card_data(card_label, num_samples=SAMPLES_PER_CLASS):
    current_scene = "clean"  # default starting scene
    preview_scene(card_label, current_scene)  # show initial preview

    print(f"\n🎥 Collecting data for: '{card_label}'")
    print("Scene types: [1] clean, [2] overlap, [3] multi")
    print("Controls: 'q' = quit, 's' = skip label, 'p' = pause, 'r' = resume, '1/2/3' = change scene\n")

    cap = cv2.VideoCapture(0)
    sample_count = 0
    frame_count = 0
    paused = False

    while sample_count < num_samples:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Camera not found or failed to capture frame.")
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1

        # Display current state on frame
        status_text = f"{card_label.upper()} | Scene: {current_scene} | {sample_count}/{num_samples}"
        if paused:
            status_text += " [PAUSED]"
        cv2.putText(frame, status_text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("📸 Card Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        # Controls
        if key == ord('q'):
            print("🛑 Quit early.")
            break
        elif key == ord('s'):
            print("⏭️ Skipped this label.")
            cap.release()
            cv2.destroyAllWindows()
            return "skipped"
        elif key == ord('p'):
            paused = True
            print("⏸️ Paused. Press 'r' to resume.")
        elif key == ord('r'):
            paused = False
            print("▶️ Resumed collection.")
        elif key == ord('1'):
            current_scene = "clean"
            print("🌿 Scene type set to CLEAN.")
            preview_scene(card_label, current_scene)
        elif key == ord('2'):
            current_scene = "overlap"
            print("🧩 Scene type set to OVERLAP.")
            preview_scene(card_label, current_scene)
        elif key == ord('3'):
            current_scene = "multi"
            print("🃏 Scene type set to MULTI.")
            preview_scene(card_label, current_scene)

        # Save frame if not paused
        if not paused and frame_count % FRAME_SKIP == 0:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{card_label}_{current_scene}_{timestamp}.jpg"
            save_path = os.path.join(DATASET_DIR, card_label, current_scene, filename)
            cv2.imwrite(save_path, frame)
            sample_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Collected {sample_count} samples for '{card_label}' ({current_scene}).")
    return "done"

# === Main Loop ===
for label in LABELS:
    input(f"\n⚙️ Press Enter to start collecting for '{label}' (or Ctrl+C to stop)...\n")
    result = collect_card_data(label)
    if result == "skipped":
        print(f"➡️ Moving on from '{label}'.\n")
        continue
    print(f"✅ Finished collecting '{label}'. Waiting before next label...\n")
    time.sleep(2)
