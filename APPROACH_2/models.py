import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    mobilenet_v3_small, mobilenet_v2, mobilenet_v3_large,
    MobileNet_V3_Small_Weights, MobileNet_V2_Weights, MobileNet_V3_Large_Weights
)
from torch.nn import Dropout

class MultiTaskMobileNetV3(nn.Module):
    """Multi-task model using MobileNetV3-Small as a shared backbone."""
    def __init__(self, num_classes_blur=4, num_classes_noise=4, num_classes_exposure=5, output_type='classifier', tasks_to_train=['blur', 'noise', 'exposure']):
        super().__init__()
        base_model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.features = base_model.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        feature_dim = base_model.classifier[0].in_features
        
        output_dim = 1 if output_type == 'regressor' else None

        if 'blur' in tasks_to_train:
            self.blur_head = nn.Sequential(
                nn.Linear(feature_dim, 1024), nn.ReLU(), Dropout(p=0.2),
                nn.Linear(1024, output_dim or num_classes_blur)
            )
        if 'noise' in tasks_to_train:
            self.noise_head = nn.Sequential(
                nn.Linear(feature_dim, 1024), nn.ReLU(), Dropout(p=0.2),
                nn.Linear(1024, output_dim or num_classes_noise)
            )
        if 'exposure' in tasks_to_train:
            self.exposure_head = nn.Sequential(
                nn.Linear(feature_dim, 1024), nn.ReLU(), Dropout(p=0.2),
                nn.Linear(1024, output_dim or num_classes_exposure)
            )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        return {
            'blur': self.blur_head(x) if hasattr(self, 'blur_head') else None,
            'noise': self.noise_head(x) if hasattr(self, 'noise_head') else None,
            'exposure': self.exposure_head(x) if hasattr(self, 'exposure_head') else None
        }

class MultiTaskMobileNetV2(nn.Module):
    """Multi-task model using MobileNetV2 as a shared backbone."""
    def __init__(self, num_classes_blur=4, num_classes_noise=4, num_classes_exposure=5, output_type='classifier'):
        super().__init__()
        base_model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = base_model.features
        
        feature_dim = base_model.classifier[1].in_features
        output_dim = 1 if output_type == 'regressor' else None

        self.blur_head = nn.Sequential(Dropout(p=0.2), nn.Linear(feature_dim, output_dim or num_classes_blur))
        self.noise_head = nn.Sequential(Dropout(p=0.2), nn.Linear(feature_dim, output_dim or num_classes_noise))
        self.exposure_head = nn.Sequential(Dropout(p=0.2), nn.Linear(feature_dim, output_dim or num_classes_exposure))
        
    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        
        return {
            'blur': self.blur_head(x),
            'noise': self.noise_head(x),
            'exposure': self.exposure_head(x)
        }


class MultiTaskMobileNetV3Large(nn.Module):
    """Multi-task model using MobileNetV3-Large as a shared backbone."""
    def __init__(self, num_classes_blur=4, num_classes_noise=4, num_classes_exposure=5, output_type='classifier'):
        super().__init__()
        base_model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        self.features = base_model.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        feature_dim = base_model.classifier[0].in_features
        output_dim = 1 if output_type == 'regressor' else None
        
        self.blur_head = nn.Sequential(
            nn.Linear(feature_dim, 1280), nn.ReLU(), Dropout(p=0.2),
            nn.Linear(1280, output_dim or num_classes_blur)
        )
        self.noise_head = nn.Sequential(
            nn.Linear(feature_dim, 1280), nn.ReLU(), Dropout(p=0.2),
            nn.Linear(1280, output_dim or num_classes_noise)
        )
        self.exposure_head = nn.Sequential(
            nn.Linear(feature_dim, 1280), nn.ReLU(), Dropout(p=0.2),
            nn.Linear(1280, output_dim or num_classes_exposure)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        return {
            'blur': self.blur_head(x),
            'noise': self.noise_head(x),
            'exposure': self.exposure_head(x)
        }