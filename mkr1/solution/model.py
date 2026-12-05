"""Мультимодальна модель: фото чека → текст із JSON."""

import time

from image_prep import cropped, prepare
from receipts import PROMPT

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
MAX_PIXELS = 3_000_000  # за 2 Мп на зімʼятому чеку суми зʼїжджали на сусідні назви
MAX_NEW_TOKENS = 3000
MAX_SECONDS = 180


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

    def is_sideways(self, path):
        image = cropped(path)
        return image.width > image.height

    def __call__(self, path, flip=False):
        """Повертає (текст відповіді, секунди генерації)."""
        image, _ = prepare(path, self.max_pixels, flip)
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
