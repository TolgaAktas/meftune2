# TRL SFTTrainer

Source: [Hugging Face TRL v1.20.0](https://github.com/huggingface/trl/blob/dd872e1bc0a1adae06d3629913d112ba23f679e2/trl/trainer/sft_trainer.py). Original SHA-256: `ef6b47c9ea841639139101ab916ed19c3ac7f471f8594655a2ddc9fbd0176d0d`. The adjacent license is upstream's Apache 2.0 license. Install the `sft` extra on Python 3.11 or newer. Helper imports point to the pinned installed TRL release. The project package is `meftune.vendor_trl`.

The conversational-input check also accepts project-prepared documents with saved assistant masks and completion boundaries. Upstream template selection and stop-token handling still run.
