"""SDXL Turbo img2img for one square frame at a time, as fast as it will go.

With 2 steps at strength 0.7 the diffusers img2img pipeline runs a single UNet step
from the second timestep. So this skips the pipeline and calls the VAE encoder, the
UNet and the VAE decoder directly, and keeps the image on the GPU in between. The
noise is the same for every frame, which keeps a still scene still.

Prompts go through Compel, so its weighting syntax works, and so does
("first prompt", "second prompt").blend(0.5, 0.5).
"""

import re
import warnings

import numpy as np
import torch
from compel import Compel, ReturnedEmbeddingsType
from diffusers import AutoencoderTiny, AutoPipelineForImage2Image

from fixed_size_dict import FixedSizeDict

LATENT_SCALE = 8
BLEND_PATTERN = re.compile(r'\("(.*?)"\s*,\s*"(.*?)"\)\.blend\((.*?),(.*?)\)')


class Stylizer:
    def __init__(self, size=1024, seed=0, steps=2, strength=0.7, compiled=True, local_files_only=True, device="cuda"):
        if size % LATENT_SCALE:
            raise ValueError("size must be a multiple of 8")
        self.size = size
        self.device = torch.device(device)
        pipe = AutoPipelineForImage2Image.from_pretrained(
            "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=local_files_only
        )
        pipe.vae = AutoencoderTiny.from_pretrained(
            "madebyollin/taesdxl", torch_dtype=torch.float16, local_files_only=local_files_only
        )
        pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        pipe.unet.to(memory_format=torch.channels_last)
        self.compiled = False
        if compiled:
            self.compiled = self.compile(pipe)
        self.pipe = pipe
        self.unet = pipe.unet
        self.vae = pipe.vae

        strength = min(max(1 / steps, strength), 1)
        start = steps - min(int(steps * strength), steps)
        if start != steps - 1:
            raise ValueError("only a single denoising step is supported: use 2 steps with strength 0.5 to 0.99")
        pipe.scheduler.set_timesteps(steps, device=self.device)
        self.timestep = pipe.scheduler.timesteps[start]
        self.sigma = float(pipe.scheduler.sigmas[start])

        self.compel = Compel(
            tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
            text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
            returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
            requires_pooled=[False, True],
            device=self.device,
        )
        self.prompt_cache = FixedSizeDict(64)
        self.prompt = None
        self.embeds = None
        self.pooled = None

        latent = size // LATENT_SCALE
        generator = torch.Generator(device=self.device).manual_seed(seed)
        self.noise = torch.randn((1, 4, latent, latent), generator=generator, device=self.device, dtype=torch.float16)
        self.time_ids = torch.tensor([[size, size, 0, 0, size, size]], device=self.device, dtype=torch.float16)

    def compile(self, pipe):
        """stable-fast is about 1.7x faster on a 4090. Returns False if it is not usable."""
        try:
            from sfast.compilers.stable_diffusion_pipeline_compiler import CompilationConfig, compile
        except Exception as exc:
            print(f"stable-fast unavailable, running uncompiled: {exc}", flush=True)
            return False
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        config = CompilationConfig.Default()
        # xformers and the fused GEGLU do not work on an RTX 5090.
        is_5090 = "5090" in torch.cuda.get_device_name(self.device)
        config.enable_xformers = not is_5090
        config.enable_fused_linear_geglu = not is_5090
        config.enable_triton = True
        config.enable_cuda_graph = True
        compile(pipe, config=config)
        return True

    def embed(self, prompt):
        if prompt not in self.prompt_cache:
            match = BLEND_PATTERN.search(prompt)
            if match:
                first, second, t1, t2 = match.groups()
                cond1, pool1 = self.embed(first)
                cond2, pool2 = self.embed(second)
                result = cond1 * float(t1) + cond2 * float(t2), pool1 * float(t1) + pool2 * float(t2)
            else:
                cond, pool = self.compel(prompt)
                result = cond.half(), pool.half()
            self.prompt_cache[prompt] = result
        return self.prompt_cache[prompt]

    def prepare(self, prompts):
        """Embeds prompts ahead of time, so that a prompt change does not cost a frame."""
        with torch.inference_mode():
            for prompt in prompts[: self.prompt_cache.max_size]:
                self.embed(prompt)

    def set_prompt(self, prompt):
        if prompt != self.prompt:
            with torch.inference_mode():
                self.embeds, self.pooled = self.embed(prompt)
            self.prompt = prompt

    def encode(self, images):
        """images: Bx3xHxW in 0..1."""
        return self.vae.encode(images * 2 - 1).latents * self.vae.config.scaling_factor

    def decode(self, latents):
        return (self.vae.decode(latents / self.vae.config.scaling_factor).sample / 2 + 0.5).clamp(0, 1)

    def denoise(self, latents):
        noisy = latents + self.sigma * self.noise
        predicted = self.unet(
            noisy / (self.sigma**2 + 1) ** 0.5,
            self.timestep,
            encoder_hidden_states=self.embeds,
            added_cond_kwargs={"text_embeds": self.pooled, "time_ids": self.time_ids},
            return_dict=False,
        )[0]
        return noisy - self.sigma * predicted

    def __call__(self, frame, prompt):
        """frame: size x size x 3 RGB uint8. Returns the same shape and type."""
        if frame.shape != (self.size, self.size, 3):
            raise ValueError(f"expected a {self.size}x{self.size} RGB frame, got {frame.shape}")
        with torch.inference_mode():
            self.set_prompt(prompt)
            pixels = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)
            pixels = pixels.permute(2, 0, 1)[None].to(torch.float16).div_(255)
            pixels = pixels.contiguous(memory_format=torch.channels_last)
            pixels = self.decode(self.denoise(self.encode(pixels)))
            return pixels[0].mul_(255).round_().byte().permute(1, 2, 0).contiguous().cpu().numpy()

    def warmup(self, runs=4):
        """The first calls after compiling trace the model, which takes a while."""
        blank = np.zeros((self.size, self.size, 3), np.uint8)
        for _ in range(runs):
            self(blank, "warmup")
