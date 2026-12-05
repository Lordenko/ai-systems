"""Мультимодальна модель: фото чека → текст із JSON."""

import time

from PIL import Image, ImageOps

from receipts import PROMPT

try:  # фото з iPhone бувають у HEIC
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
MAX_PIXELS = 2_000_000
MAX_NEW_TOKENS = 3000
MAX_SECONDS = 180


def load_image(path, max_pixels=MAX_PIXELS):
    """Відкриває фото, повертає за EXIF і зменшує до max_pixels."""
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    scale = (max_pixels / (image.width * image.height)) ** 0.5
    if scale < 1:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


class VisionExtractor:
    """Завантажує модель один раз і розпізнає чеки по одному."""

    def __init__(self, name=DEFAULT_MODEL, load_in_4bit=True, max_pixels=MAX_PIXELS):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("Потрібен GPU: у Colab оберіть Runtime → Change runtime type → T4 GPU.")

        quantization = None
        if load_in_4bit:
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
                # зоровий енкодер лишаємо без квантизації: від нього залежить читання цифр
                llm_int8_skip_modules=["visual", "lm_head"],
            )
        self.torch = torch
        self.name = name
        self.max_pixels = max_pixels
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            name,
            dtype=torch.float16,
            device_map={"": 0},
            quantization_config=quantization,
        ).eval()

    def __call__(self, path):
        """Повертає (текст відповіді, секунди генерації)."""
        image = load_image(path, self.max_pixels)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,  # для моделей з режимом міркувань
        ).to(self.model.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, max_time=MAX_SECONDS, do_sample=False
            )
        seconds = time.perf_counter() - started
        answer = output[0][inputs["input_ids"].shape[1] :]
        return self.processor.decode(answer, skip_special_tokens=True), seconds

    def close(self):
        """Звільняє GPU перед завантаженням іншої моделі."""
        del self.model
        self.torch.cuda.empty_cache()
