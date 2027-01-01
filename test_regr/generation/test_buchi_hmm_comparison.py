import math

from Tasks.buchi_hmm_comparison.run_demo import TRAIN, TEST, build_task, check_language, compare, valid


def test_shared_stream_language():
    vocab, models = build_task()
    count, _ = check_language(vocab, models)
    # 2^5 - 1 words without B, plus four placements of BC with three free A/C slots.
    assert count == 31 + 4 * 8
    assert set(TRAIN).isdisjoint(TEST)
    assert all(valid(word) for word in TRAIN + TEST)
    assert valid("AAABC")
    assert not valid("AAAAA")
    assert not valid("BCBCA")
    assert not valid("BAACC")
    assert not valid("AAACB")
    head, _ = models["Büchi"]
    prefix = list(map(vocab.label_for_token, "ACACA"))
    assert head.automaton.accepts_lasso(prefix, head.loop)
    assert not head.automaton.accepts_lasso(prefix, [vocab.label_for_token("A")])


def test_both_heads_train_and_generate(tmp_path):
    from Tasks.buchi_hmm_comparison.visualization import write_viewer

    traces = {}
    count, rows = compare(steps=2, samples=3, traces=traces)
    assert set(rows) == {"Büchi", "HMM"}
    for name, row in rows.items():
        assert math.isfinite(row["nll"]) and row["nll"] > 0
        assert valid(row["greedy"])
        assert len(row["samples"]) == 3
        assert all(valid(word) for word in row["samples"])
        graph = traces[name]["graph"]
        nodes = graph["product"]
        assert len(nodes) == (7 if name == "Büchi" else 5)
        runs = traces[name]["runs"]
        assert len(runs) == 4
        for trace, word in zip(runs, [row["greedy"], *row["samples"]]):
            assert "".join(step["token"] for step in trace) == word
            for i, step in enumerate(trace):
                move = step["product"]
                assert move["source"] == (trace[i-1]["product"]["dest"] if i else 0)
                source, dest = nodes[move["source"]], nodes[move["dest"]]
                assert source["targets"]["ABC".index(word[i])] == move["dest"]
                assert dest["b"] == word[:i+1].count("B")
                assert dest["c"] == int("C" in word[:i+1])
                assert dest["accepting"] == ("C" in word[:i+1] and word[i] != "B")
                if name == "Büchi":
                    assert (source["control"], dest["control"]) == (step["before"], step["after"])
                else:
                    assert dest["control"] == int(word[i] == "B")
                    token_prob = step["probs"]["ABC".index(word[i])]
                    assert math.isclose(sum(map(sum, move["flow"])), token_prob, abs_tol=1e-6)
                    for j, p in enumerate(step["prediction"]):
                        assert math.isclose(sum(row[j] for row in move["flow"]), token_prob*p, abs_tol=1e-6)
                assert math.isclose(sum(step["probs"]), 1, abs_tol=1e-6)
                assert step["allowed"]["ABC".index(word[i])]
                assert set(step["rules"]) == {"atMostAL", "atLeastAL", "follow"}
                assert math.isclose(sum(step["raw"]), 1, abs_tol=1e-6)
                assert math.isclose(sum(step["head"]), 1, abs_tol=1e-6)
                mass = sum(p for p, ok in zip(step["raw"], step["allowed"]) if ok)
                for j, p in enumerate(step["probs"]):
                    ok = all(rule["allowed"][j] for rule in step["rules"].values())
                    assert ok == step["allowed"][j]
                    assert math.isclose(p, step["raw"][j] / mass if ok else 0, abs_tol=1e-6)
                for key, rule in step["rules"].items():
                    spec = graph["constraints"][key]
                    assert rule["source"] == (trace[i-1]["rules"][key]["dest"] if i else 0)
                    assert spec["targets"][rule["source"]]["ABC".index(word[i])] == rule["dest"]
                    if i == 4:
                        assert spec["accepting"][rule["dest"]]
                if i and word[i-1] == "B":
                    assert step["rules"]["follow"]["allowed"] == [False, False, True]
                    assert step["probs"] == [0, 0, 1]
                if i == 4 and "C" not in word[:i]:
                    assert step["rules"]["atLeastAL"]["allowed"] == [False, False, True]
                if i == 4:
                    assert not step["allowed"][1]
                if name == "HMM":
                    assert math.isclose(sum(step["after"]), 1, abs_tol=1e-6)
                    likelihood = [p * graph["emission"][j]["ABC".index(word[i])]
                                  for j, p in enumerate(step["before"])]
                    for j, posterior in enumerate(step["after"]):
                        assert math.isclose(posterior, likelihood[j] / sum(likelihood), abs_tol=1e-6)
                        flow = sum(p * graph["transition"][k][j] for k, p in enumerate(step["after"]))
                        assert math.isclose(flow, step["prediction"][j], abs_tol=1e-6)
                    if i:
                        assert step["before"] == trace[i-1]["prediction"]
                else:
                    assert (step["before"], word[i], step["after"]) in graph["edges"]
                    assert step["before"] == (trace[i-1]["after"] if i else graph["start"])
                    if word[i] == "B":
                        assert step["after"] == "pending"
    output = tmp_path / "replay.html"
    write_viewer(output, traces, count, "AC")
    page = output.read_text(encoding="utf-8")
    assert "/*TRACE_DATA*/" not in page and '"runs":' in page
