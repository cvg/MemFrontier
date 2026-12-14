from PIL import Image


class InferenceBase:
    def predict(self, image: Image.Image, prompt: str) -> str:
        raise NotImplementedError

    def predict_batch(self, images: list, prompts: list) -> list:
        """One reply per (image, prompt). Backends without a batched forward
        answer them one after another."""
        return [self.predict(im, pr) for im, pr in zip(images, prompts)]
