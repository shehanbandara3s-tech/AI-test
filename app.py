import torch
from PIL import Image
from diffusers import QwenImageEditPipeline

# ආකෘතිය (Model) පටවන්න
pipeline = QwenImageEditPipeline.from_pretrained("Qwen/Qwen-Image-Edit")
pipeline.to(torch.bfloat16)
pipeline.to("cuda") # ඔබ GPU එකක් භාවිතා කරන්නේ නම්
 
# යෙදවුම් රූපය (Input Image) පටවන්න
image = Image.open("./1.png").convert("RGB")
 
# විධාන පෙළ සකස් කරන්න (Camera Angle Control සඳහා)
# "Change the view to a lower vantage point camera is tilted up slightly."
prompt = "Your desired edit, focusing on camera angle change"
 
inputs = {
    "image": image,
    "prompt": prompt,
    "generator": torch.manual_seed(0),
    "true_cfg_scale": 4.0,
    "negative_prompt": "low resolution, error, worst quality, low quality",
    "num_inference_steps": 50,
}
 
with torch.inference_mode():
    output = pipeline(**inputs)
    output_image = output.images[0]
    output_image.save("output_image_edit.png")