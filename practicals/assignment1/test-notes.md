#created by me

# Student test explanations

## `test_attention_ignores_future`

I ran attention on a three-token sequence twice, changing only the third
token the second time. The outputs for the first two positions should match
because causal attention blocks future positions. This test catches a
missing causal mask. It could miss an implementation where each position
attends only to itself, since those earlier outputs would still match.

## `test_make_targets_aligns_values`

I checked the exact inputs and targets returned for two rows of token IDs.
For `[5, 8, 6, 2]`, the inputs should be `[5, 8, 6]` and the targets should
be `[8, 6, 2]`. This catches accidentally returning the same IDs as both
inputs and targets, which still gives the expected shapes. It could miss a
bug where the model shifts the targets again while calculating the loss.

## `test_loss_ignores_masked_target`

I used input IDs `[4, 6]` and targets `[6, -100]`. The expected loss is the
negative log probability of token `6` at the first position. The second
target is ignored. This catches an implementation that divides the loss
by two positions instead of one valid target. It could miss an optimizer
bug because the test only runs the forward pass.