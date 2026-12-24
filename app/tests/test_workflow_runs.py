

def test_random_item_seeds_follow_the_base_seed():
    from imago.workflow_runs import _resolve_item_seed

    first = [_resolve_item_seed("random", 1234, index) for index in range(4)]
    assert first == [_resolve_item_seed("random", 1234, index) for index in range(4)]
    assert len(set(first)) == 4
    assert first != [_resolve_item_seed("random", 1235, index) for index in range(4)]
