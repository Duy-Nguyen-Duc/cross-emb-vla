# GR00T N1.5 data config for the LeRobot datasets written by the data pipelines of this repository
# (demo_data/maniskill/lerobot/<robot>, demo_data/robomimic/lerobot/<robot>): tcp pose + gripper state,
# delta end-effector actions, third-view + wrist video, one instruction per episode.
# Pass it to the fine-tuning script as --data-config baselines.gr00t.data_config:SimDataConfig.
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoColorJitter, VideoCrop, VideoResize, VideoToNumpy, VideoToTensor
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform


class SimDataConfig(BaseDataConfig):
    video_keys = ["video.image", "video.wrist_image"]
    state_keys = ["state.position", "state.rotation", "state.gripper"]
    action_keys = ["action.position", "action.rotation", "action.gripper"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self):
        return ComposedModalityTransform(transforms=[
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(apply_to=self.video_keys, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys,
                                 normalization_modes={k: "min_max" for k in self.state_keys}),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys,
                                 normalization_modes={k: "min_max" for k in self.action_keys}),
            ConcatTransform(video_concat_order=self.video_keys, state_concat_order=self.state_keys,
                            action_concat_order=self.action_keys),
            GR00TTransform(state_horizon=len(self.observation_indices), action_horizon=len(self.action_indices),
                           max_state_dim=64, max_action_dim=32),
        ])
