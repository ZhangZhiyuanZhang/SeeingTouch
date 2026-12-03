"""SeeingTouch: grounding touch in vision for contact-rich manipulation (research release).

Subpackages: policy (ResNet18 + flow matching), wam (training-only latent world model + DM-Tac VAE teacher),
led (canonical contact map -> physical LED), sensors (GelSight Mini / FlexiTac -> canonical map adapters),
dataset (LeRobotDataset v3.0 blocks -> validated index, caches, splits), training, inference.
"""
__version__ = "0.1.0"
SUPPORTED_METHODS = ("vision_only", "vision_led", "vision_led_wam", "vision_only_wam")
