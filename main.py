from transformers import pipeline
from PIL import Image

# BLIP modelini yükle
pipe = pipeline(
    "image-to-text",
    model="Salesforce/blip-image-captioning-large"
)

# Görseli aç
image = Image.open("room.jpg").convert("RGB")

# Caption üret
result = pipe(image)

# Sonucu al
caption = result[0]['generated_text']

print("\n🧠 Görsel açıklaması:")
print(caption)
