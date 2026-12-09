"""Compatibility helpers for the legacy DeepSeek-VL package."""

from __future__ import annotations


def patch_deepseek_vl_for_transformers5() -> None:
    """Patch legacy deepseek_vl classes to import/load under transformers 5."""
    import transformers.configuration_utils as configuration_utils

    configuration_utils.PretrainedConfig.__init_subclass__ = classmethod(lambda cls, **kwargs: None)


def import_deepseek_vl():
    patch_deepseek_vl_for_transformers5()
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    MultiModalityCausalLM.all_tied_weights_keys = {}
    MultiModalityCausalLM._tied_weights_keys = []
    return VLChatProcessor, MultiModalityCausalLM
