# Architecture

Audio is loaded as mono 16 kHz float audio and passed directly to the pretrained XLS-R encoder. The encoder is permanently kept in evaluation mode and has `requires_grad=False`; its outputs feed a trainable linear 40-class projection. The projection is trained with PyTorch CTC loss. Transcript text and M2 outputs do not enter inference or the training target builder.

The annotation normalizer understands the official manual L2-ARCTIC conventions: unchanged reviewed phone labels are retained, substitution and insertion targets use the perceived phone, and deletion annotations contribute no target token. Unsupported or ambiguous labels reject the entire utterance so a gap cannot silently become a false deletion. Stress digits are removed because the shared M2 inventory represents base phone identity only.

Greedy CTC decoding collapses adjacent repeats and removes blank. Export records scores, frame intervals, decoded IDs/labels and source-audio hash in the M4 v1 JSON+NPZ contract. Frame intervals use XLS-R's 20 ms stride and 25 ms receptive field. The current implementation and shape tests use a small injected encoder; actual XLS-R loading/inference awaits installing Transformers and retrieving the checkpoint.
