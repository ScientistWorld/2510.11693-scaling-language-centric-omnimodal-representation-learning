# Experiment Overview

## all_nli_text_retrieval

This experiment evaluates the paper's central text-side embedding objective on
held-out natural language inference triplets. It checks whether the reproduced
system can rank the semantically matching sentence above hard negatives while
also monitoring whether the embedding space remains well spread out.

## coco_image_text_transfer

This experiment evaluates whether the same reproduced system remains useful for
image-text matching after text-side adaptation. It uses a standard captioned
image validation set to test cross-modal transfer rather than only measuring a
text retrieval benefit.
