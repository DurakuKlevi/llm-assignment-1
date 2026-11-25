 #scores = scores.masked_fill(future, float("-inf")) in model.py

F                                                                        [100%]
================================== FAILURES ===================================
________________________ test_attention_ignores_future ________________________

    def test_attention_ignores_future():
        torch.manual_seed(0)
        attention = Attention(Config(vocab_size=32, context=3, heads=2, width=4))
    
        original = torch.randn(1, 3, 4)
        changed = original.clone()
        changed[:, 2, :] += 5.0
    
        cos = torch.ones(3, 1)
        sin = torch.zeros(3, 1)
        before = attention(original, cos, sin)
        after = attention(changed, cos, sin)
>       torch.testing.assert_close(before[:, :2, :], after[:, :2, :])
E       AssertionError: Tensor-likes are not close!
E       
E       Mismatched elements: 8 / 8 (100.0%)
E       Greatest absolute difference: 0.7434083223342896 at index (0, 0, 1) (up to 1e-05 allowed)
E       Greatest relative difference: 3.8892812728881836 at index (0, 1, 2) (up to 1.3e-06 allowed)

assignment1\tests\test_student.py:22: AssertionError
=========================== short test summary info ===========================
FAILED assignment1/tests/test_student.py::test_attention_ignores_future - Ass...
1 failed in 6.95s

after removing # : scores = scores.masked_fill(future, float("-inf"))

.                                                                        [100%]
1 passed in 5.26s