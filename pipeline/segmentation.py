import sys
from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image
import numpy as np

# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Original source code from: https://github.com/mohassan5286/Brain-Tumor-Segmentation-BRISC-2025
# Author: Hassan, M. O.
# Liscence: MIT License
# ==========================================

class SATransUNet:
    def __init__(self, checkpoint_path, source_dir, device=None):
        source_dir = Path(source_dir).expanduser().resolve()
        if not (source_dir / "model" / "UNet.py").is_file():
            raise FileNotFoundError(f"SA-TransUNet source missing: {source_dir}")
        sys.path.insert(0, str(source_dir))
        from model.UNet import UNet

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Only load trusted checkpoints.
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        # Instantiate UNet with the expected feature dimensions parameter
        feature_dims = 64
        self.model = UNet(in_channels=1, out_channels=1, feature_dims=feature_dims)

        self.model.load_state_dict(checkpoint)
        self.model = self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")

        # Match get_test_loader in the original repository, without augmentation.
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.16666122], std=[0.17487395]),
        ])

    def predict_tensor(self, single_image):
        self.model.eval()
        with torch.no_grad():
            single_image = single_image.to(self.device)
            # Generate prediction (Note: model output already contains sigmoid activation)
            pred_probability = self.model(single_image)
            # Threshold at 0.5 directly to obtain the binary mask
            pred_mask = (pred_probability > 0.5).float().squeeze(0).cpu()
        return pred_mask

    def predict(self, image):
        single_image = self.transform(image.convert("L")).unsqueeze(0)
        pred_mask = self.predict_tensor(single_image).squeeze().numpy()
        # Restore the original image grid for geometric measurements and display.
        mask = Image.fromarray((pred_mask * 255).astype(np.uint8))
        return mask.resize(image.size, Image.Resampling.NEAREST)

    def evaluate(self, seg_data_dir, batch_size=32):
        from data.data_loader_segmentation import get_test_loader
        from test_seg import evaluate_masks
        from torchmetrics.classification import BinaryJaccardIndex
        no_aug_seg_test_loader = get_test_loader(seg_data_dir, batch_size)
        iou_metric = BinaryJaccardIndex().to(self.device)
        return evaluate_masks(no_aug_seg_test_loader, self.model, iou_metric, self.device)
