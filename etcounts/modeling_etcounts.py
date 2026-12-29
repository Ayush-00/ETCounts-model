"""InternVideo2.5 chat model with SSM features and residual gating (inference only)."""
import torch
from torch import nn
from transformers import GenerationConfig
from transformers.modeling_utils import PreTrainedModel

from . import ssm
from .internvideo.configuration_internvl_chat import InternVLChatConfig
from .internvideo.conversation import get_conv_template
from .internvideo.modeling_intern_vit import InternVisionModel, has_flash_attn
from .internvideo.modeling_internlm2 import InternLM2ForCausalLM
from .internvideo.token_merging import bipartite_soft_matching, merge_wavg


class ETCountsModel(PreTrainedModel):
    config_class = InternVLChatConfig
    main_input_name = 'pixel_values'
    base_model_prefix = 'language_model'
    _supports_flash_attn_2 = True
    _no_split_modules = ['InternVisionModel', 'InternLM2DecoderLayer']

    def __init__(self, config, local_num_frames=4):
        super().__init__(config)
        self.local_num_frames = local_num_frames  # Frames per chunk.
        self.num_tome_tokens = 64                 # Tokens per chunk after merging.
        self.num_image_token = self.num_tome_tokens // local_num_frames
        self.select_layer = config.select_layer
        self.template = config.template
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version

        config.vision_config.use_flash_attn = has_flash_attn
        config.llm_config.attn_implementation = 'flash_attention_2' if has_flash_attn else 'eager'
        self.vision_model = InternVisionModel(config.vision_config)
        self.language_model = InternLM2ForCausalLM(config.llm_config)

        vit_hidden_size = config.vision_config.hidden_size
        llm_hidden_size = config.llm_config.hidden_size
        projector_input_size = vit_hidden_size * int(1 / self.downsample_ratio) ** 2
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(projector_input_size),
            nn.Linear(projector_input_size, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )

        # SSM modules. The attribute names match the checkpoint keys.
        # The residual is added before mlp1, where tokens have size
        # projector_input_size; in InternVideo2.5 this equals llm_hidden_size.
        self.residual_network = ssm.build_residual_network(llm_hidden_size)
        self.query_conditioned_weight_predictor = ssm.build_gate_predictor(llm_hidden_size)

        self.img_context_token_id = None
        self.system_message = get_conv_template(self.template).system_message
        self.last_gate = None  # Gate value of the latest generate() call.

    def _init_weights(self, module):
        ssm.init_gating_weights(module, self.residual_network, self.query_conditioned_weight_predictor)

    def merge_tokens(self, x, target_num_token):
        r"""
        x = torch.randn(10, 2560, c)
        x = merge_tokens(x, r_merge_list=[1280])
        """
        size = None
        b, p, c = x.shape
        tmp_p = p
        r_merge_list = []   #r_merge_list contains the number of tokens to remove/reduce in each merge step. First it removes 512 tokens, then 256, then 128, etc.
        assert tmp_p > target_num_token, f"{tmp_p} should greater than {target_num_token}"
        while tmp_p != target_num_token:
            if tmp_p - target_num_token <= (tmp_p // 2):
                r_merge_list.append(tmp_p - target_num_token)
                break
            else:
                r_merge_list.append(tmp_p // 2)
                tmp_p = tmp_p - (tmp_p // 2)
                
        
        head = self.config.llm_config.num_attention_heads

        dim = c // head
        for r in r_merge_list:
            metric = x.reshape(b, p, head, dim).mean(2) # [b, p, c//head]
            merge, _ = bipartite_soft_matching(
                metric, 
                r
            )
            x, size = merge_wavg(merge, x, size)        #merge weighted average
            _, p, _ = x.shape
        # x = x.reshape(-1, c)  # 300, 1024
        return x

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(n, int(h * scale_factor), int(w * scale_factor),
                   int(c / (scale_factor * scale_factor)))
        if self.ps_version == 'v1':
            pass
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        
        return x

    def extract_feature(self, pixel_values):
        """
        Returns the merged visual tokens, (chunks, 64, dim), and the SSM
        residual of each chunk, (chunks, 1, dim).
        """
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=False, return_dict=True).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=True,
                return_dict=True).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]  # Drop the class token.

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)

        # Group the tokens of consecutive frames into chunks.
        grouped = vit_embeds.reshape(
            vit_embeds.shape[0] // self.local_num_frames, -1, vit_embeds.shape[-1])

        # SSM of the unmerged tokens, then its residual.
        summary = ssm.summarize_ssm(ssm.compute_ssm(grouped))
        residual = self.residual_network(summary).unsqueeze(1)

        merged = self.merge_tokens(grouped, self.num_tome_tokens)
        return merged, residual

    def chat(self, tokenizer, pixel_values, question, generation_config, history=None, return_history=False,
             num_patches_list=None, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>', IMG_CONTEXT_TOKEN='<IMG_CONTEXT>',
             verbose=False):

        if history is None and pixel_values is not None and '<image>' not in question:
            question = '<image>\n' + question

        if num_patches_list is None:
            num_patches_list = [pixel_values.shape[0]] if pixel_values is not None else []
        assert pixel_values is None or len(pixel_values) == sum(num_patches_list)

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        template = get_conv_template(self.template)
        template.system_message = self.system_message
        eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())

        history = [] if history is None else history
        for (old_question, old_answer) in history:
            template.append_message(template.roles[0], old_question)
            template.append_message(template.roles[1], old_answer)
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()

        if verbose and pixel_values is not None:
            image_bs = pixel_values.shape[0]
            print(f'dynamic ViT batch size: {image_bs}')

        for num_patches in num_patches_list:
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)

        model_inputs = tokenizer(query, return_tensors='pt')
        input_ids = model_inputs['input_ids'].to(self.device)
        attention_mask = model_inputs['attention_mask'].to(self.device)
        generation_config['eos_token_id'] = eos_token_id
        generation_output = self.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_config
        )
        response = tokenizer.batch_decode(generation_output, skip_special_tokens=True)[0]
        response = response.split(template.sep.strip())[0].strip()
        history.append((question, response))
        if return_history:
            return response, history
        else:
            query_to_print = query.replace(IMG_CONTEXT_TOKEN, '')
            query_to_print = query_to_print.replace(f'{IMG_START_TOKEN}{IMG_END_TOKEN}', '<image>')
            if verbose:
                print(query_to_print, response)
            return response

    @torch.no_grad()
    def generate(self, pixel_values=None, input_ids=None, attention_mask=None,
                 generation_config: GenerationConfig = None, **generate_kwargs):
        assert self.img_context_token_id is not None
        input_embeds = self.language_model.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            assert input_ids.shape[0] == 1, "This example supports a batch size of 1."
            merged, residual = self.extract_feature(pixel_values)

            # Gate the SSM residual with the prompt, then add it before the projector.
            tokens, gate = ssm.apply_gated_residual(
                merged, residual, input_embeds, self.query_conditioned_weight_predictor)
            self.last_gate = gate.item()

            tokens = tokens.reshape(tokens.shape[0] * self.local_num_frames, -1, tokens.shape[-1])
            vit_embeds = self.mlp1(tokens)

            # Put the visual embeddings in place of the image placeholder tokens.
            batch, length, dim = input_embeds.shape
            input_embeds = input_embeds.reshape(batch * length, dim)
            selected = input_ids.reshape(batch * length) == self.img_context_token_id
            input_embeds[selected] = vit_embeds.reshape(-1, dim).to(input_embeds.device)
            input_embeds = input_embeds.reshape(batch, length, dim)

        return self.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            generation_config=generation_config,
            use_cache=True,
            **generate_kwargs,
        )
