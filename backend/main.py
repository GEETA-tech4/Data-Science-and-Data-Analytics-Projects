import os
import cv2
import time
import json
import speech_recognition as sr

# -------------------------------------------------
# GLOBAL DATASET PATH → Relative path for all systems
# -------------------------------------------------
# dataset folder must be inside the backend directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")


# -------------------------------------------------
# Step 1: Create dictionary of letters/digits → image paths
# -------------------------------------------------
def create_sign_dict(dataset_path=DATASET_PATH):
    sign_dict = {}

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path not found: {dataset_path}")
        return sign_dict

    for folder in sorted(os.listdir(dataset_path)):
        folder_path = os.path.join(dataset_path, folder)

        if os.path.isdir(folder_path):
            images = os.listdir(folder_path)
            if images:
                first_image = os.path.join(folder_path, images[0])

                # map both uppercase and lowercase
                sign_dict[folder.lower()] = first_image
                sign_dict[folder.upper()] = first_image

    print(f"✅ Sign dictionary created with {len(sign_dict)} entries")
    return sign_dict


# -------------------------------------------------
# Step 2: Convert text → show sign images
# -------------------------------------------------
def text_to_sign(text, sign_dict):
    print(f"\n🗣️ Converting to sign: {text}")

    text = ''.join([c for c in text if c.isalnum() or c == ' '])

    for char in text:
        if char in sign_dict:
            img_path = sign_dict[char]
            img = cv2.imread(img_path)

            if img is not None:
                cv2.imshow("Sign Language Output", img)
                cv2.waitKey(800)
            else:
                print(f"⚠️ Could not read image for '{char}'")

        elif char == " ":
            print("⏸️ Space detected (pause)")
            time.sleep(1)

        else:
            print(f"⚠️ No sign available for '{char}'")

    cv2.destroyAllWindows()


# -------------------------------------------------
# Step 3: Voice → Text
# -------------------------------------------------
def voice_to_text():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("\n🎙️ Speak now...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        print(f"✅ You said: {text}")
        return text

    except sr.UnknownValueError:
        print("❌ Sorry, could not understand your voice.")
    except sr.RequestError:
        print("⚠️ Could not request results (check internet).")

    return ""


# -------------------------------------------------
# Step 4: Stand-alone CLI menu
# -------------------------------------------------
if __name__ == "__main__":
    sign_dict = create_sign_dict()

    print("\nChoose Input Mode:")
    print("1️⃣ Text Input")
    print("2️⃣ Voice Input")
    choice = input("Enter 1 or 2: ")

    if choice == "1":
        text = input("Enter letters or digits: ")
        text_to_sign(text, sign_dict)

    elif choice == "2":
        text = voice_to_text()
        if text:
            text_to_sign(text.upper(), sign_dict)
        else:
            print("⚠️ No valid speech recognized.")

    else:
        print("❌ Invalid choice.")
