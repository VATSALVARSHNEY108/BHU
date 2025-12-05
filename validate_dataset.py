import os

ROOT = "military_object_dataset"

def check_split(split):
    img_dir = os.path.join(ROOT, split, "images")
    lbl_dir = os.path.join(ROOT, split, "labels")

    print(f"\nChecking: {split}")

    if not os.path.exists(img_dir):
        print("Missing images folder:", img_dir)
        return

    if split != "test" and not os.path.exists(lbl_dir):
        print("Missing labels folder:", lbl_dir)
        return

    images = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))}
    labels = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir)} if split != "test" else set()

    for img_name in images:
        if split != "test" and img_name not in labels:
            print("Missing label for:", img_name)

    print(f"{split}: Found {len(images)} images and {len(labels)} labels.")

def main():
    for split in ["train", "val", "test"]:
        check_split(split)

if __name__ == "__main__":
    main()
