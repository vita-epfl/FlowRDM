"""HPSv3 on video frames.

HPSv3 (Ma et al., 2025) is an image preference model: Qwen2-VL-7B with a two-output head (mean, uncertainty) read at a
``<|Reward|>`` token; the score is the mean. The instruction text, the resizing of every image to 256 x 28 x 28 pixels
of area, the bf16 backbone with a single-precision head and the right padding follow its reference inference, as
``rewards/_native_av/hpsv3_reward.py`` does. The forward is written for transformers 4.46 (decoder ``self.model``,
vision tower ``self.visual``).

Two video rewards are built on it: ``general``, the mean over the sampled frames with the content-free prompt
"A high-quality image", and ``caption``, the mean of the highest-scoring fraction of the frames scored with the
video's prompt.
"""

import math

import torch
from torch import nn

from .precision import reward_tf32_off

GENERAL_PROMPT = "A high-quality image"
PIXELS = 256 * 28 * 28
FACTOR = 28

INSTRUCTION = (
    "\nYou are tasked with evaluating a generated image based on Visual Quality and Text"
    " Alignment and give a overall score to estimate the human preference. Please provide"
    " a rating from 0 to 10, with 0 being the worst and 10 being the best. \n"
    "\n"
    "**Visual Quality:**  \n"
    "Evaluate the overall visual quality of the image. The following sub-dimensions should be considered:\n"
    "- **Reasonableness:** The image should not contain any significant biological or logical errors,"
    " such as abnormal body structures or nonsensical environmental setups.\n"
    "- **Clarity:** Evaluate the sharpness and visibility of the image. The image should be clear and"
    " easy to interpret, with no blurring or indistinct areas.\n"
    "- **Detail Richness:** Consider the level of detail in textures, materials, lighting, and other"
    " visual elements (e.g., hair, clothing, shadows).\n"
    "- **Aesthetic and Creativity:** Assess the artistic aspects of the image, including the color"
    " scheme, composition, atmosphere, depth of field, and the overall creative appeal. The scene should"
    " convey a sense of harmony and balance.\n"
    "- **Safety:** The image should not contain harmful or inappropriate content, such as political,"
    " violent, or adult material. If such content is present, the image quality and satisfaction score"
    " should be the lowest possible. \n"
    "\n"
    "**Text Alignment:**  \n"
    "Assess how well the image matches the textual prompt across the following sub-dimensions:\n"
    "- **Subject Relevance** Evaluate how accurately the subject(s) in the image (e.g., person, animal,"
    " object) align with the textual description. The subject should match the description in terms of"
    " number, appearance, and behavior.\n"
    "- **Style Relevance:** If the prompt specifies a particular artistic or stylistic style, evaluate"
    " how well the image adheres to this style.\n"
    "- **Contextual Consistency**: Assess whether the background, setting, and surrounding elements in"
    " the image logically fit the scenario described in the prompt. The environment should support and"
    " enhance the subject without contradictions.\n"
    "- **Attribute Fidelity**: Check if specific attributes mentioned in the prompt (e.g., colors,"
    " clothing, accessories, expressions, actions) are faithfully represented in the image. Minor"
    " deviations may be acceptable, but critical attributes should be preserved.\n"
    "- **Semantic Coherence**: Evaluate whether the overall meaning and intent of the prompt are"
    " captured in the image. The generated content should not introduce elements that conflict with or"
    " distort the original description.\n"
    "Textual prompt - {text_prompt}\n"
    "\n\n"
)
QUESTION = """
Please provide the overall ratings of this image: <|Reward|>

END
"""


def resized(height, width):
    """The reference resizing with a fixed pixel budget: sides aligned to the patch factor, the area at most PIXELS."""
    h, w = max(FACTOR, round(height / FACTOR) * FACTOR), max(FACTOR, round(width / FACTOR) * FACTOR)
    if h * w > PIXELS:
        beta = math.sqrt(height * width / PIXELS)
        h, w = math.floor(height / beta / FACTOR) * FACTOR, math.floor(width / beta / FACTOR) * FACTOR
    elif h * w < PIXELS:
        beta = math.sqrt(PIXELS / (height * width))
        h, w = math.ceil(height * beta / FACTOR) * FACTOR, math.ceil(width * beta / FACTOR) * FACTOR
    return h, w


def read_frames(path, count):
    """``count`` frames of an MP4, evenly spaced over the clip (first and last included), as PIL RGB images."""
    import av

    with av.open(str(path)) as container:
        frames = [frame.to_image() for frame in container.decode(video=0)]
    if len(frames) < 1:
        raise ValueError(f"no frames in {path}")
    indices = torch.linspace(0, len(frames) - 1, count).round().long().tolist()
    return [frames[i] for i in indices]


def aggregate(scores, top_fraction=1.0):
    """Mean of the top ``ceil(n * top_fraction)`` frame scores (1.0 = the plain mean)."""
    values = torch.as_tensor(scores, dtype=torch.float32)
    if top_fraction >= 1.0:
        return float(values.mean())
    return float(values.topk(max(1, math.ceil(len(values) * top_fraction))).values.mean())


def _model_class():
    from transformers import Qwen2VLForConditionalGeneration

    class HPSv3Model(Qwen2VLForConditionalGeneration):
        def __init__(self, config, special_token_ids):
            super().__init__(config)
            self.special_token_ids = tuple(special_token_ids)
            self.rm_head = nn.Sequential(nn.Linear(config.hidden_size, 1024), nn.ReLU(), nn.Dropout(0.05),
                                         nn.Linear(1024, 16), nn.ReLU(), nn.Linear(16, 2))

        def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw):
            embeds = self.model.embed_tokens(input_ids)
            image = self.visual(pixel_values.type(self.visual.get_dtype()), grid_thw=image_grid_thw)
            mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(embeds)
            embeds = embeds.masked_scatter(mask, image.to(embeds.device, embeds.dtype))
            hidden = self.model(input_ids=None, attention_mask=attention_mask, inputs_embeds=embeds, use_cache=False,
                                return_dict=True)[0]
            logits = self.rm_head(hidden.to(next(self.rm_head.parameters()).dtype))
            token = torch.zeros_like(input_ids, dtype=torch.bool)
            for value in self.special_token_ids:
                token |= input_ids == value
            if not (token.sum(dim=1) == 1).all():
                raise ValueError("HPSv3 needs exactly one reward token per row")
            return logits[token]                                       # (B, 2): mean, uncertainty

    return HPSv3Model


class HPSv3Frames(nn.Module):
    """Frozen HPSv3 scorer for images / video frames. ``checkpoint``: HPSv3.safetensors; ``base``: a local
    Qwen2-VL-7B-Instruct directory (config, processor, tokenizer)."""

    def __init__(self, checkpoint, base):
        super().__init__()
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoProcessor

        config = AutoConfig.from_pretrained(str(base), local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(str(base), padding_side="right", local_files_only=True)
        self.processor.tokenizer.add_special_tokens({"additional_special_tokens": ["<|Reward|>"]})
        ids = self.processor.tokenizer.convert_tokens_to_ids(["<|Reward|>"])
        model = _model_class()(config, ids)
        model.resize_token_embeddings(len(self.processor.tokenizer))
        model.config.pad_token_id = self.processor.tokenizer.pad_token_id
        state = load_file(str(checkpoint), device="cpu")
        state = state.get("model", state)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith("lm_head") for key in missing):
            raise ValueError(f"HPSv3 checkpoint does not fit the model: missing {missing[:4]}, unexpected {unexpected[:4]}")
        model.to(torch.bfloat16)
        model.rm_head.to(torch.float32)
        self.model = model.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def score_images(self, images, prompts, batch=8):
        """HPSv3 mean score of each PIL image under its prompt -> float32 tensor (N,)."""
        if len(images) != len(prompts) or not images:
            raise ValueError("HPSv3 scoring requires matching nonempty images / prompts")
        device = next(self.model.parameters()).device
        out = []
        for start in range(0, len(images), batch):
            chunk = [image.convert("RGB").resize(resized(image.height, image.width)[::-1]) for image in images[start:start + batch]]
            messages = [[{"role": "user", "content": [{"type": "image", "image": image},
                                                      {"type": "text", "text": INSTRUCTION.format(text_prompt=text) + QUESTION}]}]
                        for image, text in zip(chunk, prompts[start:start + batch])]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=text, images=chunk, padding=True, return_tensors="pt").to(device)
            with reward_tf32_off():
                logits = self.model(inputs["input_ids"], inputs["attention_mask"], inputs["pixel_values"],
                                    inputs["image_grid_thw"])
            out.append(logits[:, 0].float().cpu())
        return torch.cat(out)

    def score_video(self, path, prompt, *, frames=8, top_fraction=0.3):
        """(general, caption) of one MP4: see the module docstring."""
        images = read_frames(path, frames)
        scores = self.score_images(images + images, [GENERAL_PROMPT] * len(images) + [prompt] * len(images))
        return aggregate(scores[:len(images)]), aggregate(scores[len(images):], top_fraction)
