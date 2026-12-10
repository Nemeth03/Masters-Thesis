import math
import random
import unittest
from unittest.mock import Mock, call, patch

from test_tokenization import TokenizationTestCase, setUpModule


def first_occurrence_positions(tokens):
    seen = set()
    positions = []
    for index, token in enumerate(tokens):
        if token not in seen:
            seen.add(token)
            positions.append(index)
    return positions


class LocalReuseSimulationTests(TokenizationTestCase):
    def test_one_token_starts_with_identifier_zero(self):
        tokens = self.app.simulateWordReuseGrowth(1, 0.5, 0.2, 0.5, 42)
        self.assertEqual(tokens, [0])

    def test_certain_innovation_creates_a_new_identifier_at_every_step(self):
        tokens = self.app.simulateWordReuseGrowth(12, 1.0, 0.0, 1.0, 42)
        self.assertEqual(tokens, list(range(12)))

    def test_no_innovation_falls_back_to_global_reuse_without_neighbors(self):
        tokens = self.app.simulateWordReuseGrowth(12, 0.0, 0.0, 1.0, 42)
        self.assertEqual(tokens, [0] * 12)

    def test_same_seed_and_parameters_repeat_the_whole_sequence(self):
        parameters = (200, 0.85, 0.25, 0.55, 42)
        first_run = self.app.simulateWordReuseGrowth(*parameters)
        second_run = self.app.simulateWordReuseGrowth(*parameters)
        self.assertEqual(len(first_run), 200)
        self.assertEqual(first_run, second_run)

    def test_changing_q_preserves_the_positions_of_new_tokens(self):
        global_run = self.app.simulateWordReuseGrowth(200, 0.85, 0.25, 0.0, 42)
        local_run = self.app.simulateWordReuseGrowth(200, 0.85, 0.25, 1.0, 42)
        innovation_positions = first_occurrence_positions(global_run)
        self.assertGreater(len(innovation_positions), 1)
        self.assertLess(len(innovation_positions), len(global_run))
        self.assertEqual(first_occurrence_positions(local_run), innovation_positions)
        self.assertNotEqual(global_run, local_run)

    def test_q_zero_samples_past_occurrences_including_repeated_tokens(self):
        choices_from = []

        def choose_first(pool):
            choices_from.append(list(pool))
            return pool[0]

        reuse_rng = Mock()
        reuse_rng.random.return_value = 0.0
        reuse_rng.choice.side_effect = choose_first
        event_rng = Mock()
        event_rng.random.side_effect = [0.1, 0.9, 0.9]
        with patch.object(random, "Random", side_effect=[reuse_rng, event_rng]):
            tokens = self.app.simulateWordReuseGrowth(4, 0.5, 0.0, 0.0, 42)

        self.assertEqual(tokens, [0, 1, 0, 0])
        self.assertEqual(choices_from, [[0, 1], [0, 1, 0]])
        reuse_rng.choices.assert_not_called()

    def test_q_one_weights_existing_neighbors_by_their_frequencies(self):
        reuse_rng = Mock()
        reuse_rng.random.return_value = 0.0
        reuse_rng.choices.side_effect = [[0], [1], [0], [0], [1]]
        event_rng = Mock()
        event_rng.random.side_effect = [0.1, 0.9, 0.9, 0.9, 0.1, 0.9, 0.9]
        with patch.object(random, "Random", side_effect=[reuse_rng, event_rng]):
            tokens = self.app.simulateWordReuseGrowth(8, 0.5, 0.0, 1.0, 42)

        self.assertEqual(tokens, [0, 1, 0, 1, 0, 2, 0, 1])
        neighbors = reuse_rng.choices.call_args.args[0]
        weights = reuse_rng.choices.call_args.kwargs["weights"]
        self.assertEqual(dict(zip(neighbors, weights)), {1: 2, 2: 1})
        reuse_rng.choice.assert_not_called()


class LocalReuseFittingTests(TokenizationTestCase):
    def test_only_one_token_type_gives_no_local_reuse_observations(self):
        _, _, q, observations = self.app.fitWordReuseGrowth(["a"] * 30)
        self.assertEqual(observations, 0)
        self.assertEqual(q, 0.0)

    def test_alternating_existing_neighbors_favors_q_one(self):
        tokens = ["a", "b"] * 20
        _, _, q, observations = self.app.fitWordReuseGrowth(tokens)
        self.assertEqual(observations, len(tokens) - 2)
        self.assertEqual(q, 1.0)

    def test_repeats_outside_the_neighbor_set_favor_q_zero(self):
        tokens = ["a"] * 20 + ["b"] * 20
        _, _, q, observations = self.app.fitWordReuseGrowth(tokens)
        self.assertEqual(observations, 19)
        self.assertEqual(q, 0.0)

    def test_fit_and_scoring_produce_a_simulation_of_the_input_length(self):
        tokens = ["a", "b", "c", "a", "b", "a", "d", "b"] * 12
        scale, decay, sequence_q, observations = self.app.fitWordReuseGrowth(tokens)
        self.assertGreater(scale, 0.0)
        self.assertLessEqual(scale, 1.0)
        self.assertGreaterEqual(decay, 0.0)
        self.assertGreater(observations, 0)

        real_graph = self.app.buildAdjacencyGraph(tokens)
        target = self.app.measureNetwork(real_graph)
        scores = self.app.scoreLocalReuseParameters(
            target, len(tokens), scale, decay, sequence_q, [42, 43, 44]
        )
        self.assertIn(round(sequence_q, 4), scores)
        best_q = min(scores, key=scores.__getitem__)
        self.assertTrue(math.isfinite(scores[best_q]))

        simulated = self.app.simulateWordReuseGrowth(len(tokens), scale, decay, best_q, 42)
        simulated_graph = self.app.buildAdjacencyGraph(simulated)
        self.assertEqual(len(simulated), len(tokens))
        self.assertEqual(set(simulated_graph.nodes), set(simulated))


class LocalReuseScoringTests(TokenizationTestCase):
    def test_identical_network_metrics_have_zero_error(self):
        metrics = {"clustering": 0.5, "meanDegree": 4.0, "gamma": 2.0}
        self.assertEqual(self.app.wordReuseFitError(metrics, metrics), 0.0)

    def test_relative_errors_are_averaged_across_the_three_metrics(self):
        target = {"clustering": 0.5, "meanDegree": 4.0, "gamma": 2.0}
        simulated = {"clustering": 0.25, "meanDegree": 5.0, "gamma": 3.0}
        self.assertAlmostEqual(self.app.wordReuseFitError(target, simulated), 5 / 12)

    def test_zero_target_clustering_uses_absolute_error(self):
        target = {"clustering": 0.0, "meanDegree": 2.0, "gamma": math.nan}
        simulated = {"clustering": 0.4, "meanDegree": 2.0, "gamma": math.nan}
        self.assertAlmostEqual(self.app.wordReuseFitError(target, simulated), 0.2)

    def test_unavailable_target_gamma_is_left_out_of_the_score(self):
        target = {"clustering": 0.5, "meanDegree": 4.0, "gamma": math.nan}
        simulated = {"clustering": 0.5, "meanDegree": 4.0, "gamma": 3.0}
        self.assertEqual(self.app.wordReuseFitError(target, simulated), 0.0)

    def test_unavailable_simulated_gamma_gives_infinite_error_when_required(self):
        target = {"clustering": 0.5, "meanDegree": 4.0, "gamma": 2.0}
        simulated = {"clustering": 0.5, "meanDegree": 4.0, "gamma": math.nan}
        self.assertEqual(self.app.wordReuseFitError(target, simulated), math.inf)

    def test_parameter_search_uses_the_median_and_the_same_seeds_for_each_q(self):
        target = {"clustering": 0.0, "meanDegree": 1.0, "gamma": math.nan}
        seeds = [42, 43, 44]
        candidates = sorted([step / 10 for step in range(11)] + [0.37])
        with (
            patch.object(self.app, "simulateWordReuseGrowth", return_value=[0, 1]) as simulate,
            patch.object(self.app, "wordReuseFitError", side_effect=[0.1, 0.9, 0.2] * 12),
        ):
            scores = self.app.scoreLocalReuseParameters(target, 2, 0.8, 0.2, 0.37, seeds)

        self.assertEqual(scores, dict.fromkeys(candidates, 0.2))
        self.assertEqual(
            simulate.call_args_list,
            [call(2, 0.8, 0.2, q, seed) for q in candidates for seed in seeds],
        )


if __name__ == "__main__":
    unittest.main()
