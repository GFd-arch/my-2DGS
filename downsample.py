from PIL import Image
import os

input_dir = "processed/bikes/input"
output_dir = "processed/bikes_down/input"

os.makedirs(output_dir, exist_ok=True)

for img_name in os.listdir(input_dir):
    img = Image.open(os.path.join(input_dir, img_name))
    img = img.resize((800,800))
    img.save(os.path.join(output_dir, img_name))

print("done")