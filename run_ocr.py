from paddleocr import PaddleOCR
import os

ocr = PaddleOCR(use_textline_orientation=True, lang='en')

img_dir = "my_images"

for img_name in os.listdir(img_dir):
    if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    img_path = os.path.join(img_dir)
    print(f"\nProcessing: {img_name}")

    try:
        result = ocr.predict(os.path.join(img_dir, img_name))

        texts = result[0]["rec_texts"]
        scores = result[0]["rec_scores"]

        for text, score in zip(texts, scores):
            print(f"{text}  (confidence: {score:.2f})")

    except Exception as e:
        print(f"Failed to process {img_name}: {e}")
