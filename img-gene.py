import os
import random
import torch
import gradio as g
from PIL import Image
from dotenv import load_dotenv
from diffusers import StableDiffusionPipeline
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    use_auth_token=HF_TOKEN
)
pipe.enable_attention_slicing()
pipe.enable_sequential_cpu_offload()

def Imageshow(prompt):
    if not prompt:
        return None

    response = client.models.generate_content(
        model="gemini-1.5-flash",
        contents=f"Translate this into English: {prompt}"
    )
    prompt_en = response.text

    seed = random.randint(0, 999999)
    generator = torch.manual_seed(seed)

    image = pipe(
        prompt_en,
        height=512,
        width=512,
        guidance_scale=7.5,
        generator=generator
    ).images[0]

    return image

g.Interface(
    fn=Imageshow,
    inputs=g.Textbox(label="Describe image (any language)"),
    outputs=g.Image(label="Generated Image"),
    title="IMG-GENE",
    description="CPU-only image generation using Stable Diffusion + Gemini translation"
).launch()
