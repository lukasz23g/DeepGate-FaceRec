"""Embedding models for face recognition and deep metric learning."""

from typing import Literal, Self

import torch
import torch.nn as nn
import torchvision.models as models


class FaceEmbeddingNet(nn.Module):
    """Backbone neural network with projection head for hypersphere metric embeddings.

    Adapts a vision backbone (e.g. ResNet, MobileNet) to output an L2-normalized
    d-dimensional feature vector on the unit hypersphere.

    Attributes:
        backbone_name: Name of the convolutional architecture.
        embedding_dim: Dimensionality of the target metric space (d).
        backbone_net: The feature extraction network.
        embedding_head: 2-Linear layer mapping backbone features to embedding_dim.

    Note:
        The models backbone can be taken from torchvision,
        The following code can be used as example for resnet18.

        ```python
        import torchvision.models as models
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        ```
    """

    def __init__(
        self,
        backbone: Literal["resnet18", "mobilenet_v3_small"] = "resnet18",
        embedding_dim: int = 128,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        """Initializes FaceEmbeddingNet.

        Args:
            backbone: Choice of vision backbone ('resnet18' or 'mobilenet_v3_small').
            embedding_dim: Dimension of the output embedding vector.
            pretrained: If True, initializes with ImageNet pre-trained weights.
            freeze_backbone: If True, freezes backbone layers and trains only the head.
        """
        super().__init__()
        self.backbone_name = backbone
        self.embedding_dim: int = embedding_dim  # number of output features per photo
        self.pretrained: bool = pretrained  # load pretrained weights
        self.freeze_backbone: bool = (
            freeze_backbone  # freeze backbone weights and train the classifier only
        )

        if self.backbone_name == "resnet18":  # load resnet18 backbone /w or /wout weights
            self.backbone_net = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )

            classifier_in_feat = (
                self.backbone_net.fc.in_features
            )  # default classifier in features
            self.backbone_net.fc = nn.Identity()  # replace default classifier with identity

        elif (
            self.backbone_name == "mobilenet_v3_small"
        ):  # load mobilenet backbone /w or /wout weights
            self.backbone_net = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            )

            classifier_in_feat = self.backbone_net.classifier[
                0
            ].in_features  # default classifier in features
            self.backbone_net.classifier = (
                nn.Identity()
            )  # replace default classifier with identity

        else:  # any other backbone name passed
            raise ValueError("Model should be 'resnet18' or 'mobilenet_v3_small'.")

        if freeze_backbone:
            self.backbone_net.eval()  # freeze batchnorm weigths, don't use dropouts
            for parameter in self.backbone_net.parameters():
                parameter.requires_grad_(False)  # switch off gradient calc and updates

        # custom projection_ head with 2 linear layers and ReLU between
        self.embedding_head = nn.Sequential(
            nn.Linear(
                in_features=classifier_in_feat,
                out_features=(self.embedding_dim + classifier_in_feat) // 2,
            ),
            nn.ReLU(),
            nn.Linear(
                in_features=(self.embedding_dim + classifier_in_feat) // 2,
                out_features=self.embedding_dim,
            ),
        )

    def train(self, mode: bool = True) -> Self:  # overwrite train mode to keep freeze_backbone
        """Set training mode while keeping a frozen backbone in evaluation mode."""
        super().train(mode)

        if self.freeze_backbone:  # keep backbone in eval() mode
            self.backbone_net.eval()

        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts and L2-normalizes face embeddings.

        Args:
            x: Input face images of shape (B, 3, H, W).

        Returns:
            L2-normalized embeddings of shape (B, embedding_dim).
        """
        x = self.backbone_net(x)
        x = self.embedding_head(x)
        x = torch.nn.functional.normalize(
            x, p=2, dim=1
        )  # dim=1 - normalize each row independently
        return x
