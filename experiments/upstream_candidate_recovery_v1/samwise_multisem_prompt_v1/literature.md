# Literature Boundary: Multi-Semantic Prompts for SAMWISE

## Verified Mechanism

SAMWISE's CMT adapters already use full text tokens in HSA/VTA/TVA inside
the early-fusion stack. The sharp interface change is after CMT: the
default code stores `state = txt[:,0]` (CLS; optional motion prompt) before
calling the SAM2 prompt encoder. `PromptEncoder._embed_text` already accepts
`[B,K,768]` and projects it to `[B,K,256]`; the mask decoder can consume
multiple sparse prompts.

## Closest Work and Novelty Boundary

- [SAMWISE, CVPR 2025](https://arxiv.org/abs/2411.17646), [code](https://github.com/ClaudiaCuttano/SAMWISE):
  full token early fusion but CLS/motion prompt compression after CMT.
- [TQF, ACM MM 2025](https://arxiv.org/abs/2509.13722):
  static appearance / intra-frame interaction / inter-frame motion queries;
  not a SAM2 multi-token prompt interface.
- [ReVIOSa / InterRVOS, CVPR 2026](https://arxiv.org/abs/2506.02356),
  [code](https://github.com/cvlab-kaist/InterRVOS):
  actor/target role tokens enter a SAM2 decoder, but refer to two different
  interaction roles rather than entity/action/relation prompts for one target.
- [VLT, TPAMI](https://arxiv.org/abs/2210.15871): multiple input-related
  language queries for RIS, not SAM2 decoder prompts.
- [GLUS, CVPR 2025](https://arxiv.org/abs/2504.07962): object contrastive
  learning with MLLM SEG tokens, but not role-specific prompt interaction.
- [TGL, arXiv 2025](https://arxiv.org/abs/2508.11955): temporal grounding and
  object-moment supervision; still uses the CLS/verb prompt interface.
- [ReferDINO, ICCV 2025](https://arxiv.org/abs/2501.14607): dense cross-modal
  object queries and text-to-visual grounding, not the SAM2 sparse-prompt path.
- [CrossVLT, IEEE TMM](https://arxiv.org/abs/2408.07539): bidirectional early
  vision-language fusion, not role-specific decoder prompts.

The only defensible narrow contribution is a causal, lightweight interface
that maps SAMWISE's already-adapted text tokens into interacting
entity/action/relation prompt slots before a shared mask decoder. Multi-token
prompting, complete-token fusion, role tokens, and phrase decomposition are
not new by themselves.
