"""Grad-CAM: which parts of a poster drive the model's genre prediction.

Grad-CAM weights the last convolutional feature maps by the gradient of the predicted
class score, giving a coarse heatmap of the regions that pushed the prediction up.
"""
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model.eval()
        self.layer = target_layer or model.layer4      # last conv block of a ResNet
        self._acts, self._grads = None, None
        self.layer.register_forward_hook(self._save_acts)
        self.layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, module, inp, out):
        self._acts = out.detach()

    def _save_grads(self, module, grad_in, grad_out):
        self._grads = grad_out[0].detach()

    def __call__(self, image: torch.Tensor, class_idx: int = None):
        """image: [3, H, W] normalized tensor. Returns (heatmap [H, W] in 0..1, class_idx, probs)."""
        x = image.unsqueeze(0).to(next(self.model.parameters()).device).requires_grad_(True)
        logits = self.model(x)
        probs = torch.softmax(logits, 1)[0].detach().cpu().numpy()
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self._grads.mean(dim=(2, 3), keepdim=True)          # importance of each feature map
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.cpu().numpy(), class_idx, probs


def denormalize(image: torch.Tensor, mean, std) -> np.ndarray:
    m, s = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
    return (image.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
