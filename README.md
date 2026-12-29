# ETCounts: inference code

Inference code for **Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs** (WACV 2027), built on InternVideo2.5. It shows how the self-similarity matrix (SSM) and the query-conditioned residual gating sit inside the video-language model.

**Dataset:** [Q-Count](https://github.com/Ayush-00/Q-Count-dataset), the mixed-video counting dataset.

## Architecture

```
frames -> InternViT -> pixel shuffle -> group into 4-frame chunks
                                           |
                     +---------------------+---------------------+
                     |                                           |
             token merging (64 tokens)          SSM -> 8x8 max-pool -> MLP
                     |                                           |
                     |              prompt embeddings -> gate ---x
                     |                                           |
                     +--------------------- + <------------------+
                                            |
                                     projector (mlp1) -> InternLM2
```

| What | Where |
|---|---|
| SSM, pooling, residual MLP, gate | `etcounts/ssm.py` |
| SSM computed from unmerged tokens | `ETCountsModel.extract_feature` in `etcounts/modeling_etcounts.py` |
| Gated residual added before the projector | `ETCountsModel.generate` in the same file |
| Token merging | `etcounts/internvideo/token_merging.py` |
| Upstream InternVideo2.5 code | `etcounts/internvideo/` |

## Setup

A CUDA GPU is required. FlashAttention 2 is used if `flash-attn` is installed.

```bash
pip install -r requirements.txt
```

## Run

```bash
python inference.py --model-path /path/to/etcounts-checkpoint --video /path/to/video.mp4
```

```
You: How many repetitive squat actions happen in the video?
```

The ETCounts weights will be released soon.

`--model-path` must hold the weights, `config.json` and tokenizer files. After each answer the script prints the gate value that scaled the SSM residual.

## Citation

```bibtex
@inproceedings{Gupta2027ETCounts,
  title={Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs},
  author={Gupta, Ayush and Li, Yan and Parthasarathy, Srinivas and Thomas, Jim},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2027}
}
```
