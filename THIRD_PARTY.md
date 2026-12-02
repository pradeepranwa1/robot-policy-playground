# Upstream software, models and assets

This project downloads dependencies into cloud images and persistent Modal volumes. It does not bundle model weights, robot meshes, warehouse scenes, simulator distributions, or third-party repositories.

| Component | Source / terms |
| --- | --- |
| OpenPI and π₀.₅ | [Repository and license files](https://github.com/Physical-Intelligence/openpi); applicable backbone/model terms also apply |
| LIBERO | [Repository](https://github.com/Lifelong-Robot-Learning/LIBERO) |
| Isaac Sim and supplied USD assets | [NVIDIA documentation](https://docs.isaacsim.omniverse.nvidia.com/); distribution and asset-specific terms apply |
| Isaac Lab | [Repository](https://github.com/isaac-sim/IsaacLab) |
| Isaac GR00T | [Repository](https://github.com/NVIDIA/Isaac-GR00T) |
| GR00T N1.7 LIBERO weights | [Model card](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) |
| G1 Factory and its controllers | [Repository](https://github.com/NVlabs/G1-Factory) |
| G1 Factory GR00T weights | [Model card](https://huggingface.co/nvidia/G1-Factory-GR00T-1.7) |
| G1 Factory assets | [Dataset card](https://huggingface.co/datasets/nvidia/G1-Factory) |
| Cosmos Reason2 backbone | [Model card and gated access](https://huggingface.co/nvidia/Cosmos-Reason2-2B) |

The small JSON fixture in `groot-lab/reference/` is an extracted public modality contract used by adapter tests. Its exact source revision is recorded in that directory. Follow upstream terms when downloading, using or redistributing any of these components.
