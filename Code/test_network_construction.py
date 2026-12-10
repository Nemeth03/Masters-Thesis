from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from test_tokenization import TokenizationTestCase, setUpModule


class NetworkConstructionTests(TokenizationTestCase):
    def assert_graph(self, graph, nodes, edges):
        self.assertEqual(set(graph.nodes), set(nodes))
        self.assertEqual(
            {frozenset(edge) for edge in graph.edges},
            {frozenset(edge) for edge in edges},
        )

    def test_empty_sequence_produces_an_empty_network(self):
        graph = self.app.buildAdjacencyGraph([])
        self.assert_graph(graph, [], [])

    def test_single_token_is_kept_as_an_isolated_node(self):
        graph = self.app.buildAdjacencyGraph(["a"])
        self.assert_graph(graph, ["a"], [])
        self.assertEqual(graph.degree["a"], 0)

    def test_repeated_single_token_does_not_create_self_loops(self):
        graph = self.app.buildAdjacencyGraph(["a", "a", "a", "a"])
        self.assert_graph(graph, ["a"], [])

    def test_two_distinct_tokens_create_one_undirected_edge(self):
        graph = self.app.buildAdjacencyGraph(["a", "b"])
        self.assert_graph(graph, ["a", "b"], [("a", "b")])
        self.assertFalse(graph.is_directed())
        self.assertTrue(graph.has_edge("b", "a"))

    def test_repeated_pairs_are_collapsed_without_weights(self):
        graph = self.app.buildAdjacencyGraph(["a", "b", "a", "b", "a"])
        self.assert_graph(graph, ["a", "b"], [("a", "b")])
        self.assertFalse(graph.is_multigraph())
        self.assertEqual(dict(graph["a"]["b"]), {})

    def test_only_consecutive_tokens_are_connected(self):
        graph = self.app.buildAdjacencyGraph(["a", "b", "c", "d"])
        self.assert_graph(
            graph, ["a", "b", "c", "d"], [("a", "b"), ("b", "c"), ("c", "d")]
        )

    def test_repeated_tokens_inside_a_sequence_do_not_break_adjacency(self):
        graph = self.app.buildAdjacencyGraph(["a", "b", "b", "c"])
        self.assert_graph(graph, ["a", "b", "c"], [("a", "b"), ("b", "c")])

    def test_return_to_first_token_closes_a_triangle(self):
        graph = self.app.buildAdjacencyGraph(["a", "b", "c", "a"])
        self.assert_graph(graph, ["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
        self.assertEqual(dict(graph.degree), {"a": 2, "b": 2, "c": 2})

    def test_triangle_with_a_leaf_has_expected_network_metrics(self):
        graph = self.app.buildAdjacencyGraph(["a", "b", "c", "a", "d"])
        metrics = self.app.measureNetwork(graph)
        self.assertEqual(dict(graph.degree), {"a": 3, "b": 2, "c": 2, "d": 1})
        self.assertAlmostEqual(metrics["meanDegree"], 2.0)
        self.assertAlmostEqual(metrics["clustering"], 7 / 12)

    def test_reversing_token_order_gives_the_same_undirected_network(self):
        tokens = ["a", "b", "c", "a", "d"]
        forward = self.app.buildAdjacencyGraph(tokens)
        backward = self.app.buildAdjacencyGraph(tokens[::-1])
        self.assert_graph(backward, forward.nodes, forward.edges)

    def test_accepts_integer_token_ids_used_by_local_reuse(self):
        graph = self.app.buildAdjacencyGraph([0, 0, 1, 0, 2, 1])
        self.assert_graph(graph, [0, 1, 2], [(0, 1), (0, 2), (1, 2)])

    def test_retained_punctuation_becomes_a_node_between_words(self):
        graph = self.app.buildAdjacencyGraph(["áno", ",", "nie"])
        self.assert_graph(graph, ["áno", ",", "nie"], [("áno", ","), (",", "nie")])

    def test_zipf_analysis_and_graph_builder_agree_on_network_size(self):
        tokens = ["a", "a", "b", "a", "c", "d", "c"]
        graph = self.app.buildAdjacencyGraph(tokens)
        stats = self.app.calculateZipfStatistics(tokens)
        self.assert_graph(graph, ["a", "b", "c", "d"], [("a", "b"), ("a", "c"), ("c", "d")])
        self.assertEqual(stats["nodes"], graph.number_of_nodes())
        self.assertEqual(stats["edges"], graph.number_of_edges())
        self.assertEqual(stats["tokens"], len(tokens))

    def test_processed_file_connects_sentences_with_or_without_punctuation(self):
        # Parse a fixed UDPipe response to test the app's whole path from file to graph.
        pipeline = Mock()
        pipeline.process.return_value = "\n".join((
            "1\tÁno\táno\tINTJ\t_\t_\t_\t_\t_\t_",
            "2\t,\t,\tPUNCT\t_\t_\t_\t_\t_\t_",
            "3\tčítam\tčítať\tVERB\t_\t_\t_\t_\t_\t_",
            "4\t.\t.\tPUNCT\t_\t_\t_\t_\t_\t_",
            "",
            "1\tPeter\tPeter\tPROPN\t_\t_\t_\t_\t_\t_",
            "2\tspí\tspať\tVERB\t_\t_\t_\t_\t_\t_",
            "3\t.\t.\tPUNCT\t_\t_\t_\t_\t_\t_",
        ))
        with TemporaryDirectory() as directory:
            self.app.inputTextFile = Path(directory) / "sample.txt"
            self.app.inputTextFile.write_text("Áno, čítam. Peter spí.", encoding="utf-8")
            with patch.object(self.app, "getUdpipePipeline", return_value=pipeline):
                without_punctuation = self.app.processTextFile()
                with_punctuation = self.app.processTextFile({"comma": ",", "period": "."})

        self.assert_graph(
            self.app.buildAdjacencyGraph(without_punctuation),
            ["áno", "čítať", "peter", "spať"],
            [("áno", "čítať"), ("čítať", "peter"), ("peter", "spať")],
        )
        self.assert_graph(
            self.app.buildAdjacencyGraph(with_punctuation),
            ["áno", ",", "čítať", ".", "peter", "spať"],
            [
                ("áno", ","), (",", "čítať"), ("čítať", "."),
                (".", "peter"), ("peter", "spať"), ("spať", "."),
            ],
        )


if __name__ == "__main__":
    unittest.main()
