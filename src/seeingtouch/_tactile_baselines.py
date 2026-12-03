"""Placeholder: the tactile-encoder baselines of the paper (CNN on raw depth, T3, Sparsh, AnyTouch2 with LoRA) are NOT part
of this release. They depend on third-party pretrained weights with their own licences and are not needed to reproduce
SeeingTouch / SeeingTouch-WAM. Importing this module raises a clear error instead of failing obscurely."""
raise ImportError("tactile-encoder baselines (vision_rawdepth, vision_t3_lora, vision_sparsh_lora, vision_anytouch2_lora) "
                  "are not included in the SeeingTouch release; supported methods: vision_only, vision_led, vision_led_wam, "
                  "vision_only_wam")
