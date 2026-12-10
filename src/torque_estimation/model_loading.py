"""Restore torque estimators by architecture tag."""

from .model import ModelConfig, TorqueTransformer
from .model_concat import (
    ARCHITECTURE as CONCAT_ARCHITECTURE,
    SHARED_ARCHITECTURE as SHARED_CONCAT_ARCHITECTURE,
    ConcatModelConfig, SharedContextTransformerConcat, TorqueTransformerConcat,
)
from .shared_context import ARCHITECTURE as SHARED_ARCHITECTURE, SharedContextTransformer
from .model_dual_rate import (
    ARCHITECTURE as DUAL_RATE_ARCHITECTURE, DualRateConfig, SharedContextDualRateTransformer,
)
from .model_transformer import (
    ARCHITECTURE as HISTORY_TRANSFORMER_ARCHITECTURE,
    SHARED_ARCHITECTURE as SHARED_HISTORY_TRANSFORMER_ARCHITECTURE,
    HistoryTransformerConfig, SharedContextTransformerHistory, TorqueTransformerHistory,
)
from .task_states import TASK_STATES


def model_from_checkpoint(checkpoint: dict, *, require_shared: bool = False) -> TorqueTransformer:
    """Load weights strictly; untagged checkpoints retain the original model."""
    architecture = checkpoint.get("architecture")
    types = {
        None: (ModelConfig, TorqueTransformer, False),
        SHARED_ARCHITECTURE: (ModelConfig, SharedContextTransformer, True),
        CONCAT_ARCHITECTURE: (ConcatModelConfig, TorqueTransformerConcat, False),
        SHARED_CONCAT_ARCHITECTURE: (ConcatModelConfig, SharedContextTransformerConcat, True),
        HISTORY_TRANSFORMER_ARCHITECTURE: (HistoryTransformerConfig, TorqueTransformerHistory, False),
        SHARED_HISTORY_TRANSFORMER_ARCHITECTURE: (HistoryTransformerConfig, SharedContextTransformerHistory, True),
        DUAL_RATE_ARCHITECTURE: (DualRateConfig, SharedContextDualRateTransformer, True),
    }
    if architecture not in types:
        raise ValueError(f"unknown checkpoint architecture: {architecture!r}")
    config_type, model_type, shared = types[architecture]
    if require_shared and not shared:
        raise ValueError("this operation requires a shared-context checkpoint")
    config = config_type.from_checkpoint(checkpoint["model_config"])
    if (config.prediction_hz is not None
            and checkpoint.get("sample_hz", config.prediction_hz) != config.prediction_hz):
        raise ValueError(f"dual-rate checkpoint must predict at {config.prediction_hz} Hz")
    model = model_type(config)
    if "task_state_names" in checkpoint:
        if (architecture not in (SHARED_CONCAT_ARCHITECTURE, DUAL_RATE_ARCHITECTURE)
                or tuple(checkpoint["task_state_names"]) != TASK_STATES):
            raise ValueError("unsupported task state checkpoint architecture or label order")
        model.enable_task_state_head()
    model.load_state_dict(checkpoint["state_dict"])
    return model
