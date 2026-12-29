<div align="center">

# Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs

**WACV 2027**

[Ayush Gupta](https://ayush-00.github.io/)<sup>1,2,3*</sup>, Yan Li<sup>3</sup>, Srinivas Parthasarathy<sup>3</sup>, Jim Thomas<sup>3</sup>

<sup>1</sup>Capital One &nbsp; <sup>2</sup>Johns Hopkins University &nbsp; <sup>3</sup>Amazon<br>
<sup>*</sup>Work done as an intern at Amazon

[![Project Page](https://img.shields.io/badge/Project-Page-2563eb)](https://ayush-00.github.io/etcounts-website/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.28588-b31b1b)](https://arxiv.org/abs/2612.28588)
[![Dataset](https://img.shields.io/badge/Dataset-Q--Count-2ea44f)](https://github.com/Ayush-00/Q-Count-dataset)

<img src="assets/teaser.png" alt="ETCounts counts the pushups spread across a long video with several activities" width="95%">

</div>

## Overview

Video-LLMs compress visual tokens to fit long videos into the language model, which discards the fine-grained repetitions needed for counting. **ETCounts** computes self-similarity matrices (SSMs) on the visual tokens *before* they are merged, and adds that information back through a residual that is gated by the text query.

This repository holds the inference code for ETCounts on InternVideo2.5.

## Architecture

<div align="center">
<img src="assets/architecture.png" alt="Overview of the ETCounts architecture" width="90%">
</div>

1. **Self-similarity module.** Visual tokens are grouped into bags of 4 frames. A cosine SSM is computed for each bag before token merging.
2. **Token merging.** Each bag is merged down to 64 tokens.
3. **Token enhancement.** The SSM of each bag produces a residual that corrects its merged tokens.
4. **Decoding.** The enhanced tokens pass through the connector to the LLM (InternLM2).

### Query-conditioned residual gating

<div align="center">
<img src="assets/residual_gating.png" alt="Residual network R and gating network G" width="45%">
</div>

For each bag $b$, the residual network $R$ maps the SSM, max-pooled to 8×8, to a feature $f_b = R(S_b)$. The gating network $G$ predicts a scalar $\alpha = G(q) \in (0, 1)$ from the mean of the prompt embeddings $q$. The enhanced tokens are

$$\widehat{\mathcal{V}_b} = \widehat{v_b} + \alpha \, f_b$$

### Where to find it in the code

| Component | Location |
|---|---|
| SSM, pooling, residual network $R$, gating network $G$ | [`etcounts/ssm.py`](etcounts/ssm.py) |
| SSM computed on unmerged tokens | `ETCountsModel.extract_feature` in [`etcounts/modeling_etcounts.py`](etcounts/modeling_etcounts.py) |
| Gated residual added before the connector (`mlp1`) | `ETCountsModel.generate` in the same file |
| Token merging | [`etcounts/internvideo/token_merging.py`](etcounts/internvideo/token_merging.py) |
| Upstream InternVideo2.5 code | [`etcounts/internvideo/`](etcounts/internvideo/) |

## Installation

A CUDA GPU is required. FlashAttention 2 is used if `flash-attn` is installed.

```bash
git clone https://github.com/Ayush-00/ETCounts-model.git
cd ETCounts-model
pip install -r requirements.txt
```

## Inference

The ETCounts weights will be released soon.

```bash
python inference.py --model-path /path/to/etcounts-checkpoint --video /path/to/video.mp4
```

```
You: How many repetitive squat actions happen in the video?
```

`--model-path` must hold the weights, `config.json` and tokenizer files. Type `reset` to start a new conversation and `exit` to quit. After each answer the script prints the gate value $\alpha$.

## Citation

```bibtex
@inproceedings{Gupta2027ETCounts,
  title={Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs},
  author={Gupta, Ayush and Li, Yan and Parthasarathy, Srinivas and Thomas, Jim},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2027}
}
```

## Acknowledgements

This code builds on [InternVideo2.5](https://github.com/OpenGVLab/InternVideo), [InternVL](https://github.com/OpenGVLab/InternVL), [InternLM](https://github.com/InternLM/InternLM) and [ToMe](https://github.com/facebookresearch/ToMe).
