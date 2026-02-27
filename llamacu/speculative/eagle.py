from .. import C
from .tree_drafter import LLM_with_tree_drafter

import torch
from transformers import PretrainedConfig

class EagleConfig(PretrainedConfig):
    def __init__(
        self,
        num_hidden_layers=1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.eagle_num_layers = num_hidden_layers

class LLM_with_eagle(LLM_with_tree_drafter):
    def __init__(self,
                 eagle_path,
                 base_path,
                 num_iter=6,
                 topk_per_iter=10,
                 tree_size=60,
                 V=15000,
                 num_meta_classes=2000,
                 topk_meta_classes=10,
                 first_token_topk_meta_classes=1000,
                 using_meta_clf=False,
                 using_ffn_meta_clf=False,
                 ffn_meta_hidden_size=1024,
                 use_stream_priorities=False,
                 calc_stream_priority=0,
                 meta_stream_priority=0,
                 **kwargs):
        super().__init__(
            "eagle", eagle_path, base_path,
            tree_size = tree_size,
            use_stream_priorities=use_stream_priorities,
            calc_stream_priority=calc_stream_priority,
            meta_stream_priority=meta_stream_priority,
            **kwargs
        )

        self.using_meta_clf = using_meta_clf
        self.using_ffn_meta_clf = using_ffn_meta_clf
        self.ffn_meta_hidden_size = ffn_meta_hidden_size
        self.eagle_path = eagle_path
        self.eagle_config = EagleConfig.from_pretrained(eagle_path)

        C.init_eagle_model(
            self.eagle_config.eagle_num_layers,
            self.eagle_config.intermediate_size,
            self.eagle_config.num_attention_heads,
            self.eagle_config.num_key_value_heads,
            self.eagle_config.hidden_size // self.eagle_config.num_attention_heads, # head_dim
            self.eagle_config.rms_norm_eps,
            num_iter,
            topk_per_iter,
            self.tree_size,
            V,
            self.dtype_int,
            num_meta_classes,
            topk_meta_classes,
            first_token_topk_meta_classes,
            self.using_meta_clf,
            self.using_ffn_meta_clf,
            self.ffn_meta_hidden_size
        )

    def _load(self, name, param, dtype=None, cls=None):
        if cls == self.drafter_type:
            if name == "token_id_remap":
                C.load_model(f"{cls}.{name}", param.data_ptr())
                return
            if name == "token_id2meta_id":
                C.load_model(f"{cls}.{name}", param.data_ptr())
                return
            if dtype is None:
                dtype = self.dtype
            param = param.contiguous().to(dtype)
            if 'embed_tokens' in name:
                return
            if 'fc' in name and 'meta_clf' not in name:
                if 'weight' in name:
                    param1 = param[..., :param.shape[-1] // 2].contiguous()
                    param2 = param[..., param.shape[-1] // 2:].contiguous()
                    C.load_model(f"{cls}.{name.replace('fc', 'fc1')}", param1.data_ptr())
                    C.load_model(f"{cls}.{name.replace('fc', 'fc2')}", param2.data_ptr())
                else: # bias
                    C.load_model(f"{cls}.{name.replace('fc', 'fc1')}", param.data_ptr())
            elif "meta_clf.weight" == name and not self.using_ffn_meta_clf:
                meta_embed_weight = param[..., :param.shape[-1] // 2].contiguous()
                meta_hidden_weight = param[..., param.shape[-1] // 2:].contiguous()
                C.load_model(f"{cls}.{name.replace('meta_clf', 'meta_clf1')}", meta_embed_weight.data_ptr())
                C.load_model(f"{cls}.{name.replace('meta_clf', 'meta_clf2')}", meta_hidden_weight.data_ptr())
            elif "meta_clf.fc1.weight" == name and self.using_ffn_meta_clf:
                meta_embed_weight = param[..., :param.shape[-1] // 2].contiguous()
                meta_hidden_weight = param[..., param.shape[-1] // 2:].contiguous()
                C.load_model(f"{cls}.{name.replace('meta_clf', 'meta_clf1')}", meta_embed_weight.data_ptr()) #meta_clf1.fc1.weight
                C.load_model(f"{cls}.{name.replace('meta_clf', 'meta_clf2')}", meta_hidden_weight.data_ptr()) #meta_clf2.fc1.weight
            elif "meta_clf.fc2.weight" == name and self.using_ffn_meta_clf:
                name = "meta_clf1.weight" # we only use meta_clf1 for fc2
                C.load_model(f"{cls}.{name}", param.data_ptr())
            else:
                print(f"Loading {cls}.{name}")
                C.load_model(f"{cls}.{name}", param.data_ptr())
        else:
            super()._load(name, param, dtype)
