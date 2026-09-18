# OneTrainer dataset: _j1aa11

- Type: `identity`
- Trigger: `j1aa11`
- Source images: 72, all individually captioned
- Curated training images: 30 in `selected/`
- Resolution area: 1024 with portrait, square, and landscape buckets
- Captions: same-basename UTF-8 `.txt` files; every line starts with the trigger

## OneTrainer main branch

Use the Krea 2 LoRA preset, set the concept file to `concepts.json`, enable aspect-ratio bucketing, and use resolution 1024. The concept points to the manually reviewed `selected/` subset. The complete 72-image source set remains in `images/`.

The selected set is: 0001, 0002, 0004, 0005, 0006, 0007, 0009, 0010,
0011, 0015, 0017, 0018, 0020, 0023, 0024, 0026, 0029, 0030, 0032, 0033,
0036, 0040, 0041, 0042, 0045, 0048, 0050, 0053, 0059, and 0064. It favors
identity clarity and varied framing, setting, lighting, clothing, hair styling,
and camera angle while limiting near-duplicate beauty close-ups and heavily
occluded or highly theatrical looks.

## FixIt issue #17 implementation

`fixit-krea2-lokr-config.template.json` mirrors the merged FixIt character-training recipe: Krea-2-Raw, 1024 buckets, factor-24 decomposed LoKr with vec trick, NEG_SQUARE, Automagic3, INT_W8A8/BF16, batch 1, and 31 epochs. It uses a rolling epoch backup so optimizer checkpoints do not accumulate. That recipe requires FixIt's pinned OneTrainer compatibility fork; official OneTrainer main does not guarantee the fork-specific combination.

Authentication cookies, browser sessions, screenshots, and raw media are not included. Review the parent dataset's contact sheets before training.
