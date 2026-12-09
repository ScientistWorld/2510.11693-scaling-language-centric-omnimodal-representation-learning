# Experiment Overview

Both experiments score the same kind of artifact: one embedding per item,
compared by cosine similarity. Each is run on the visible `train` split and the
held-out `test` split.

## all_nli_text_retrieval (weight 0.4)

This experiment asks whether the embedding space places sentences with the
same meaning close together. The setting is fine-grained: the closest wrong
answers are contradictions of the same premise.

- Each held-out premise must retrieve an entailed hypothesis from a pool of
  about 12k candidates.
- `hard_negative_accuracy` checks the direct entailed-versus-contradicting
  comparison for the same premise.

This is the in-domain measure: it is the kind of signal the allowed training
data provides.

## coco_image_text_retrieval (weight 0.6)

This experiment asks whether embedding quality carries over to images,
although no image-text pairs are available for training.

- Captions retrieve their image among 5,000 images, and images retrieve one
  of their captions among 25,000.
- It is the main test of the problem: does the method transfer to another
  modality?
- It also guards the constraint. A method that sharpens sentence matching at
  the cost of cross-modal alignment loses more here than it gains in the text
  experiment.
